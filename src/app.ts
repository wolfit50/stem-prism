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
import { StemSeparator } from './services/stem-separator.js'
import type { AnalysisResult } from './types.js'

export interface AppOptions {
  workerToken?: string
  maxUploadMb?: number
  separator?: StemSeparator
  extractor?: AudioFeatureExtractor
  basicPitch?: BasicPitchTranscriber
  /** 可选自定义解码函数（用于 HTTP 集成测试） */
  analyzeFileOverride?: (filePath: string) => Promise<AnalysisResult>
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
  separator: StemSeparator
  basicPitch: BasicPitchTranscriber
} {
  const workerToken = (options.workerToken ?? process.env.WORKER_TOKEN ?? '').trim()
  const maxUploadMb = options.maxUploadMb ?? parsePositiveEnv(process.env.MAX_UPLOAD_MB, 150)
  const maxUploadBytes = Math.max(1, Math.floor(maxUploadMb * 1024 * 1024))
  const separator = options.separator ?? new StemSeparator()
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
    const st = separator.getStatus()
    const bp = basicPitch.getStatus()
    return {
      ok: st.modelReady,
      engine: 'demucs-onnx-v1',
      provider: st.provider,
      model: st.model,
      modelReady: st.modelReady,
      basicPitchReady: bp.ready,
      sessionLoaded: st.sessionLoaded,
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

    const st = separator.getStatus()
    if (!st.modelReady && !options.analyzeFileOverride) {
      return reply.code(503).send({ error: `Model not ready: ${st.model}` })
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
        }
      }

      if (!hasFile) {
        return reply.code(400).send({ error: 'Missing audio file field' })
      }
      if (truncated) {
        return reply.code(413).send({ error: `Audio file exceeds ${maxUploadMb}MB limit` })
      }

      const result = await queue.add<AnalysisResult>(async () => {
        if (options.analyzeFileOverride) {
          return options.analyzeFileOverride(tmpFile)
        }
        const stereo = await extractor.decodeToStereoPCM(tmpFile, 44100)
        const mixMono = mixStereoToMono(stereo)
        const stems = await separator.separateToMonoStems(stereo)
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

  return { app, separator, basicPitch }
}
