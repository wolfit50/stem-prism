import fs from 'node:fs'
import path from 'node:path'
import type { ExecutionProviderChoice, MonoStems, StereoPCM } from '../types.js'

/** HTDemucs 标准 7.8s 输入窗口采样点数（44.1kHz） */
export const HTDEMUCS_SEGMENT_SAMPLES = 343_980

/** 单段推理回调：输入 [1, 2, segLen] Planar Float32，输出 [1, 4, 2, segLen]（顺序：drums, bass, other, vocals） */
export type ChunkRunner = (input: Float32Array, segmentSamples: number) => Promise<Float32Array>

interface OrtSessionLike {
  inputNames: readonly string[]
  outputNames: readonly string[]
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: Float32Array }>>
  release(): Promise<void>
}

interface OrtModuleLike {
  Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => unknown
  InferenceSession: {
    create(modelPath: string, options?: { executionProviders?: string[] }): Promise<OrtSessionLike>
  }
}

export interface StemSeparatorOptions {
  modelPath?: string
  provider?: ExecutionProviderChoice
  overlap?: number
  idleReleaseMs?: number
  segmentSamples?: number
  /** 可选自定义推理器（用于单元测试，避免依赖 300MB ONNX 模型） */
  customRunner?: ChunkRunner
}

export function resolveExecutionProviders(choice: ExecutionProviderChoice, platform = process.platform): string[] {
  if (choice === 'dml') return ['dml', 'cpu']
  if (choice === 'cuda') return ['cuda', 'cpu']
  if (choice === 'coreml') return ['coreml', 'cpu']
  if (choice === 'cpu') return ['cpu']

  if (platform === 'win32') return ['dml', 'cpu']
  if (platform === 'darwin') return ['coreml', 'cpu']
  return ['cpu']
}

/**
 * HTDemucs ONNX 4 分轨推理引擎：
 * - 7.8s 滑窗 Overlap-Add（线性互补淡入淡出 + 权重归一化，零接缝爆音）
 * - 每段返回立刻下混为单声道累加，避免保留立体声 4 轨翻倍内存
 * - 空闲超时自动释放 ONNX Session / 显存
 */
export class StemSeparator {
  private readonly modelPath: string
  private readonly providers: string[]
  private readonly overlap: number
  private readonly idleReleaseMs: number
  private readonly segmentSamples: number
  private readonly customRunner?: ChunkRunner

  private ortModule: OrtModuleLike | null = null
  private session: OrtSessionLike | null = null
  private idleTimer: ReturnType<typeof setTimeout> | null = null

  constructor(options: StemSeparatorOptions = {}) {
    this.modelPath = path.resolve(options.modelPath ?? process.env.DEMUCS_MODEL_PATH ?? './models/htdemucs-dml.onnx')
    const rawProvider = (options.provider ?? (process.env.DEMUCS_EXECUTION_PROVIDER as ExecutionProviderChoice) ?? 'auto')
    this.providers = resolveExecutionProviders(rawProvider)
    const rawOverlap = options.overlap ?? Number(process.env.DEMUCS_OVERLAP ?? 0.25)
    this.overlap = Math.min(0.5, Math.max(0.1, Number.isFinite(rawOverlap) ? rawOverlap : 0.25))
    this.idleReleaseMs = options.idleReleaseMs ?? Number(process.env.DEMUCS_IDLE_RELEASE_MS ?? 120_000)
    this.segmentSamples = options.segmentSamples ?? HTDEMUCS_SEGMENT_SAMPLES
    this.customRunner = options.customRunner
  }

  getStatus() {
    const modelReady = Boolean(this.customRunner) || fs.existsSync(this.modelPath)
    return {
      model: path.basename(this.modelPath),
      modelPath: this.modelPath,
      modelReady,
      provider: this.providers[0],
      providers: this.providers,
      sessionLoaded: Boolean(this.session),
    }
  }

  private scheduleIdleRelease(): void {
    if (this.idleTimer) clearTimeout(this.idleTimer)
    if (this.idleReleaseMs <= 0 || this.customRunner) return
    this.idleTimer = setTimeout(() => {
      void this.release()
    }, this.idleReleaseMs)
    this.idleTimer.unref?.()
  }

  async release(): Promise<void> {
    if (this.idleTimer) {
      clearTimeout(this.idleTimer)
      this.idleTimer = null
    }
    if (this.session) {
      const s = this.session
      this.session = null
      await s.release()
    }
  }

  private async ensureSession(): Promise<{ ort: OrtModuleLike; session: OrtSessionLike }> {
    if (!fs.existsSync(this.modelPath)) {
      throw new Error(`HTDemucs ONNX model not found at ${this.modelPath}`)
    }
    if (!this.ortModule) {
      try {
        this.ortModule = (await import('onnxruntime-node')) as unknown as OrtModuleLike
      } catch (err) {
        throw new Error(`onnxruntime-node is not installed or failed to load: ${err instanceof Error ? err.message : String(err)}`)
      }
    }
    if (!this.session) {
      this.session = await this.ortModule.InferenceSession.create(this.modelPath, {
        executionProviders: this.providers,
      })
    }
    return { ort: this.ortModule, session: this.session }
  }

  private async runChunk(input: Float32Array): Promise<Float32Array> {
    if (this.customRunner) {
      return this.customRunner(input, this.segmentSamples)
    }
    const { ort, session } = await this.ensureSession()
    const inputName = session.inputNames[0]
    const outputName = session.outputNames[0]
    const tensor = new ort.Tensor('float32', input, [1, 2, this.segmentSamples])
    const results = await session.run({ [inputName]: tensor })
    const out = results[outputName]?.data
    if (!out || out.length < 4 * 2 * this.segmentSamples) {
      throw new Error(`Unexpected HTDemucs output shape (expected >= ${4 * 2 * this.segmentSamples} floats, got ${out?.length ?? 0})`)
    }
    return out
  }

  /**
   * 滑窗 4 分轨推理并流式下混为 4 条单声道 Float32Array
   */
  async separateToMonoStems(
    stereo: StereoPCM,
    onProgress?: (ratio: number) => void,
  ): Promise<MonoStems> {
    const totalSamples = Math.min(stereo.left.length, stereo.right.length)
    const segLen = this.segmentSamples
    const drums = new Float32Array(totalSamples)
    const bass = new Float32Array(totalSamples)
    const other = new Float32Array(totalSamples)
    const vocals = new Float32Array(totalSamples)

    if (totalSamples === 0) {
      return { drums, bass, other, vocals, sampleRate: stereo.sampleRate }
    }

    const weightSum = new Float32Array(totalSamples)
    const stride = Math.max(1, Math.floor(segLen * (1 - this.overlap)))
    const fadeLen = Math.min(segLen >> 1, segLen - stride)

    // 预计算段内淡入淡出窗（非重叠区为 1，重叠区采用余弦平方窗保证平滑衔接）
    const win = new Float32Array(segLen)
    win.fill(1)
    for (let i = 0; i < fadeLen; i++) {
      const w = 0.5 - 0.5 * Math.cos((Math.PI * (i + 0.5)) / fadeLen)
      win[i] = w
      win[segLen - 1 - i] = w
    }

    const starts: number[] = []
    for (let s = 0; s < totalSamples; s += stride) {
      starts.push(s)
      if (s + segLen >= totalSamples) break
    }

    const chunkInput = new Float32Array(2 * segLen)
    const stemTargets = [drums, bass, other, vocals]
    const stemStride = 2 * segLen

    try {
      for (let idx = 0; idx < starts.length; idx++) {
        const start = starts[idx]
        const validLen = Math.min(segLen, totalSamples - start)

        chunkInput.fill(0)
        chunkInput.set(stereo.left.subarray(start, start + validLen), 0)
        chunkInput.set(stereo.right.subarray(start, start + validLen), segLen)

        const out = await this.runChunk(chunkInput)

        for (let i = 0; i < validLen; i++) {
          const w = starts.length === 1 ? 1 : win[i]
          const dst = start + i
          weightSum[dst] += w
          for (let stemIdx = 0; stemIdx < 4; stemIdx++) {
            const base = stemIdx * stemStride
            const monoVal = (out[base + i] + out[base + segLen + i]) * 0.5
            stemTargets[stemIdx][dst] += monoVal * w
          }
        }

        onProgress?.((idx + 1) / starts.length)
      }

      // 按累加权重归一化，确保任意位置均为精确单位增益
      for (let i = 0; i < totalSamples; i++) {
        const w = weightSum[i]
        if (w > 1e-6) {
          const invW = 1 / w
          drums[i] *= invW
          bass[i] *= invW
          other[i] *= invW
          vocals[i] *= invW
        }
      }

      return { drums, bass, other, vocals, sampleRate: stereo.sampleRate }
    } finally {
      this.scheduleIdleRelease()
    }
  }
}
