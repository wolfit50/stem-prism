import crypto from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { pipeline } from 'node:stream/promises'
import Fastify, { type FastifyInstance, type FastifyRequest, type FastifyReply } from 'fastify'
import multipart from '@fastify/multipart'
import PQueue from 'p-queue'
import { AudioFeatureExtractor, mixStereoToMono } from './dsp/audio-feature-extractor.js'
import { BasicPitchTranscriber } from './services/basic-pitch-transcriber.js'
import { ScnetTranSeparator } from './services/scnet-tran-separator.js'
import { StemSeparator } from './services/stem-separator.js'
import type { AnalysisResult, IStemSeparator, StemModelId } from './types.js'

const SUPPORTED_MODELS: readonly StemModelId[] = ['htdemucs', 'scnet-tran']

export function isStemModelId(value: string): value is StemModelId {
  return value === 'htdemucs' || value === 'scnet-tran'
}

export function resolveDefaultModel(raw: string | undefined): StemModelId {
  const normalized = raw?.trim().toLowerCase()
  return normalized && isStemModelId(normalized) ? normalized : 'htdemucs'
}

export interface AppOptions {
  workerToken?: string
  maxUploadMb?: number
  /** 兼容旧入参：单分离器模式，自动挂载到对应模型 ID 并作为默认模型 */
  separator?: IStemSeparator
  /** 多分离器映射（可选覆盖 htdemucs / scnet-tran 实例） */
  separators?: Partial<Record<StemModelId, IStemSeparator>>
  /** 默认分离模型（缺省读取环境变量 STEM_MODEL，再回退 htdemucs） */
  defaultModel?: StemModelId
  extractor?: AudioFeatureExtractor
  basicPitch?: BasicPitchTranscriber
  /** 可选自定义解码函数（用于 HTTP 集成测试） */
  analyzeFileOverride?: (filePath: string, model: StemModelId) => Promise<AnalysisResult>
}

function parsePositiveEnv(raw: string | undefined, fallback: number): number {
  if (raw === undefined || raw.trim() === '') return fallback
  const parsed = Number(raw)
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback
}

function timingSafeEqualStr(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'utf8')
  const bufB = Buffer.from(b, 'utf8')
  if (bufA.length !== bufB.length) return false
  return crypto.timingSafeEqual(bufA, bufB)
}

export function createApp(options: AppOptions = {}): {
  app: FastifyInstance
  separator: IStemSeparator
  separators: Record<StemModelId, IStemSeparator>
  basicPitch: BasicPitchTranscriber
  releaseAll: () => Promise<void>
} {
  const workerToken = (options.workerToken ?? process.env.WORKER_TOKEN ?? '').trim()
  const maxUploadMb = options.maxUploadMb ?? parsePositiveEnv(process.env.MAX_UPLOAD_MB, 150)
  const maxUploadBytes = Math.max(1, Math.floor(maxUploadMb * 1024 * 1024))

  const singleSeparatorId = options.separator?.getStatus().id
  const separators: Record<StemModelId, IStemSeparator> = {
    htdemucs:
      options.separators?.htdemucs ??
      (singleSeparatorId === 'htdemucs' ? options.separator! : new StemSeparator()),
    'scnet-tran':
      options.separators?.['scnet-tran'] ??
      (singleSeparatorId === 'scnet-tran' ? options.separator! : new ScnetTranSeparator()),
  }

  const defaultModel: StemModelId =
    options.defaultModel ??
    singleSeparatorId ??
    resolveDefaultModel(process.env.STEM_MODEL)

  let activeModel: StemModelId = defaultModel

  const extractor = options.extractor ?? new AudioFeatureExtractor()
  const basicPitch = options.basicPitch ?? new BasicPitchTranscriber()
  const queue = new PQueue({ concurrency: 1 })

  const app = Fastify({ logger: true })

  app.register(multipart, {
    limits: {
      fileSize: maxUploadBytes,
      files: 1,
    },
  })

  const isTokenValid = (req: FastifyRequest): boolean => {
    if (!workerToken) return true
    const header = req.headers['x-worker-token']
    const token = Array.isArray(header) ? header[0] : header
    return Boolean(token && timingSafeEqualStr(token, workerToken))
  }

  const checkAuth = (req: FastifyRequest, reply: FastifyReply): boolean => {
    if (!isTokenValid(req)) {
      void reply.code(401).send({ error: 'Unauthorized' })
      return false
    }
    return true
  }

  app.get('/health', async (req) => {
    const activeStatus = separators[activeModel].getStatus()
    const bp = basicPitch.getStatus()
    const availableModels = Object.fromEntries(
      SUPPORTED_MODELS.map((id) => {
        const s = separators[id].getStatus()
        return [
          id,
          {
            model: s.model,
            ready: s.modelReady,
            provider: s.provider,
            sessionLoaded: s.sessionLoaded,
            ...(s.fallbackReason ? { fallbackReason: s.fallbackReason } : {}),
          },
        ]
      }),
    )
    return {
      ok: activeStatus.modelReady,
      engine: 'demucs-onnx-v1',
      activeModel,
      defaultModel,
      provider: activeStatus.provider,
      ...(activeStatus.fallbackReason ? { fallbackReason: activeStatus.fallbackReason } : {}),
      model: activeStatus.model,
      modelReady: activeStatus.modelReady,
      availableModels,
      basicPitchReady: bp.ready,
      sessionLoaded: activeStatus.sessionLoaded,
      authRequired: Boolean(workerToken),
      authOk: isTokenValid(req),
      busy: queue.pending > 0,
      queueSize: queue.size,
    }
  })

  app.post('/analyze', async (req, reply) => {
    if (!checkAuth(req, reply)) return

    if (!req.isMultipart()) {
      return reply.code(400).send({ error: 'Expected multipart/form-data' })
    }

    const queryModelRaw = (req.query as Record<string, unknown> | undefined)?.model
    let requestedModelRaw = typeof queryModelRaw === 'string' ? queryModelRaw.trim().toLowerCase() : ''
    if (requestedModelRaw && !isStemModelId(requestedModelRaw)) {
      return reply.code(400).send({
        error: `Unsupported model "${requestedModelRaw}". Supported: ${SUPPORTED_MODELS.join(', ')}`,
      })
    }

    const tmpFile = path.join(os.tmpdir(), `sp-upload-${Date.now()}-${Math.random().toString(36).slice(2)}`)
    let hasFile = false
    let truncated = false

    try {
      const parts = req.parts()
      for await (const part of parts) {
        if (part.type === 'file') {
          if (!hasFile) {
            hasFile = true
            await pipeline(part.file, fs.createWriteStream(tmpFile))
            if (part.file.truncated) {
              truncated = true
            }
          } else {
            part.file.resume()
          }
        } else if (part.type === 'field' && part.fieldname === 'model') {
          const val = String(part.value ?? '').trim().toLowerCase()
          if (val) requestedModelRaw = val
        }
      }

      if (requestedModelRaw && !isStemModelId(requestedModelRaw)) {
        return reply.code(400).send({
          error: `Unsupported model "${requestedModelRaw}". Supported: ${SUPPORTED_MODELS.join(', ')}`,
        })
      }

      const targetModel: StemModelId = requestedModelRaw ? (requestedModelRaw as StemModelId) : defaultModel
      const targetSeparator = separators[targetModel]
      const targetStatus = targetSeparator.getStatus()
      if (!targetStatus.modelReady && !options.analyzeFileOverride) {
        return reply.code(503).send({ error: `Model not ready: ${targetStatus.model} (${targetModel})` })
      }

      if (!hasFile) {
        return reply.code(400).send({ error: 'Missing audio file field' })
      }
      if (truncated) {
        return reply.code(413).send({ error: `Audio file exceeds ${maxUploadMb}MB limit` })
      }

      const result = await queue.add<AnalysisResult>(async () => {
        // 切换分离器前先释放旧 ONNX Session，防止 8GB 显卡上多模型显存叠加
        if (activeModel !== targetModel) {
          await separators[activeModel].release()
          activeModel = targetModel
        }
        if (options.analyzeFileOverride) {
          return options.analyzeFileOverride(tmpFile, targetModel)
        }
        const stereo = await extractor.decodeToStereoPCM(tmpFile, 44100)
        const mixMono = mixStereoToMono(stereo)
        const stems = await targetSeparator.separateToMonoStems(stereo)
        const analysis = extractor.analyzeWithStems(stems, mixMono)
        if (basicPitch.isReady()) {
          try {
            const otherNotes = await basicPitch.transcribe(stems.other, stems.sampleRate)
            if (otherNotes.length > 0) {
              analysis.otherNotes = otherNotes
            }
          } catch (err) {
            app.log.warn({ err }, 'Basic Pitch transcription failed, continuing without otherNotes')
          }
        }
        return analysis
      })

      return reply.code(200).send(result)
    } finally {
      if (hasFile) {
        fs.rm(tmpFile, { force: true }, () => {})
      }
    }
  })

  const releaseAll = async (): Promise<void> => {
    await Promise.all([
      separators.htdemucs.release(),
      separators['scnet-tran'].release(),
      basicPitch.release(),
    ])
  }

  return { app, separator: separators[defaultModel], separators, basicPitch, releaseAll }
}
