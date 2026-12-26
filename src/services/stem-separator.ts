import fs from 'node:fs'
import path from 'node:path'
import type { ExecutionProviderChoice, MonoStems, StereoPCM } from '../types.js'

/** HTDemucs 标准 7.8s 输入窗口采样点数（44.1kHz） */
export const HTDEMUCS_SEGMENT_SAMPLES = 343_980

/** 单段推理回调：输入 [1, 2, segLen] Planar Float32，输出 [1, 4, 2, segLen]（顺序：drums, bass, other, vocals） */
export type ChunkRunner = (input: Float32Array, segmentSamples: number) => Promise<Float32Array>

interface OrtTensorLike {
  data: Float32Array
  dispose?: () => void
}

interface OrtSessionOptions {
  executionProviders?: string[]
  enableMemPattern?: boolean
  executionMode?: 'sequential' | 'parallel'
}

interface OrtSessionLike {
  inputNames: readonly string[]
  outputNames: readonly string[]
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensorLike>>
  release(): Promise<void>
}

interface OrtModuleLike {
  Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => OrtTensorLike
  InferenceSession: {
    create(modelPath: string, options?: OrtSessionOptions): Promise<OrtSessionLike>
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

function parseFiniteEnv(raw: string | undefined, fallback: number): number {
  if (raw === undefined || raw.trim() === '') return fallback
  const parsed = Number(raw)
  return Number.isFinite(parsed) ? parsed : fallback
}

export function resolveExecutionProviders(choice: ExecutionProviderChoice, platform = process.platform): string[] {
  if (choice === 'webgpu') return ['webgpu', 'cpu']
  if (choice === 'dml') return ['dml', 'cpu']
  if (choice === 'cuda') return ['cuda', 'cpu']
  if (choice === 'coreml') return ['coreml', 'cpu']
  if (choice === 'cpu') return ['cpu']

  if (platform === 'win32') return ['webgpu', 'dml', 'cpu']
  if (platform === 'darwin') return ['coreml', 'cpu']
  return ['cpu']
}

/**
 * HTDemucs ONNX 4 分轨推理引擎：
 * - 7.8s 滑窗 Overlap-Add（首尾不淡出、重叠区余弦互补窗 + 权重归一化，全曲精确单位增益）
 * - 每段返回立刻下混为单声道累加并释放原生 Tensor，避免显存/内存堆积
 * - 空闲超时自动释放 ONNX Session / 显存（新任务进入时自动取消旧定时器）
 */
export class StemSeparator {
  private readonly modelPath: string
  private providers: string[]
  private readonly overlap: number
  private readonly idleReleaseMs: number
  private readonly segmentSamples: number
  private readonly customRunner?: ChunkRunner
  private fallbackReason: string | null = null

  private ortModule: OrtModuleLike | null = null
  private session: OrtSessionLike | null = null
  private idleTimer: ReturnType<typeof setTimeout> | null = null

  constructor(options: StemSeparatorOptions = {}) {
    const rawModelPath = options.modelPath?.trim() || process.env.DEMUCS_MODEL_PATH?.trim() || './models/htdemucs-dml.onnx'
    this.modelPath = path.resolve(rawModelPath)
    const rawProvider = (
      options.provider ??
      (process.env.DEMUCS_EXECUTION_PROVIDER?.trim() as ExecutionProviderChoice | undefined) ??
      'auto'
    )
    this.providers = resolveExecutionProviders(rawProvider)
    const rawOverlap = options.overlap ?? parseFiniteEnv(process.env.DEMUCS_OVERLAP, 0.25)
    this.overlap = Math.min(0.5, Math.max(0.1, Number.isFinite(rawOverlap) ? rawOverlap : 0.25))
    const rawIdleMs = options.idleReleaseMs ?? parseFiniteEnv(process.env.DEMUCS_IDLE_RELEASE_MS, 120_000)
    this.idleReleaseMs = Math.max(0, Number.isFinite(rawIdleMs) ? rawIdleMs : 120_000)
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
      overlap: this.overlap,
      idleReleaseMs: this.idleReleaseMs,
      ...(this.fallbackReason ? { fallbackReason: this.fallbackReason } : {}),
    }
  }

  private clearIdleTimer(): void {
    if (this.idleTimer) {
      clearTimeout(this.idleTimer)
      this.idleTimer = null
    }
  }

  private scheduleIdleRelease(): void {
    this.clearIdleTimer()
    if (this.idleReleaseMs <= 0) return
    this.idleTimer = setTimeout(() => {
      void this.release()
    }, this.idleReleaseMs)
    this.idleTimer.unref?.()
  }

  async release(): Promise<void> {
    this.clearIdleTimer()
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
      const sessionOptions: OrtSessionOptions = {
        executionProviders: this.providers,
      }
      // DirectML 与 WebGPU 后端在复杂图上需关闭 memPattern 并采用串行执行以保证显存与数值稳定
      if (this.providers[0] === 'dml' || this.providers[0] === 'webgpu') {
        sessionOptions.enableMemPattern = false
        sessionOptions.executionMode = 'sequential'
      }
      this.session = await this.ortModule.InferenceSession.create(this.modelPath, sessionOptions)
    }
    return { ort: this.ortModule, session: this.session }
  }

  /**
   * 抽样校验分轨输出数值合法性：正常 [-1, 1] 归一化音频经 HTDemucs 分轨后峰值通常 < 3.0，
   * 若硬件加速后端（如部分 DirectML 驱动）产生 NaN/Infinity 或幅值爆炸（> 10.0），立即判定为异常。
   */
  private isOutputNumericallySane(data: Float32Array): boolean {
    const step = Math.max(1, Math.floor(data.length / 4096))
    for (let i = 0; i < data.length; i += step) {
      const v = data[i]
      if (!Number.isFinite(v) || Math.abs(v) > 10.0) {
        return false
      }
    }
    return true
  }

  private async runChunk(input: Float32Array): Promise<{ data: Float32Array; dispose: () => void }> {
    const executeOnce = async (): Promise<{ data: Float32Array; dispose: () => void }> => {
      if (this.customRunner) {
        const data = await this.customRunner(input, this.segmentSamples)
        return { data, dispose: () => {} }
      }
      const { ort, session } = await this.ensureSession()
      const inputName = session.inputNames[0]
      const outputName = session.outputNames[0]
      const inputTensor = new ort.Tensor('float32', input, [1, 2, this.segmentSamples])
      try {
        const results = await session.run({ [inputName]: inputTensor })
        const outTensor = results[outputName]
        const out = outTensor?.data
        if (!out || out.length < 4 * 2 * this.segmentSamples) {
          outTensor?.dispose?.()
          throw new Error(`Unexpected HTDemucs output shape (expected >= ${4 * 2 * this.segmentSamples} floats, got ${out?.length ?? 0})`)
        }
        return {
          data: out,
          dispose: () => {
            outTensor.dispose?.()
          },
        }
      } finally {
        inputTensor.dispose?.()
      }
    }

    const fallbackToCpuAndRetry = async (reason: string): Promise<{ data: Float32Array; dispose: () => void }> => {
      await this.release()
      this.providers = ['cpu']
      this.fallbackReason = reason
      return executeOnce()
    }

    try {
      const first = await executeOnce()
      if (this.providers[0] !== 'cpu' && !this.isOutputNumericallySane(first.data)) {
        const brokenProvider = this.providers[0]
        first.dispose()
        return fallbackToCpuAndRetry(`${brokenProvider} numerical overflow detected; switched to cpu`)
      }
      return first
    } catch (err) {
      // WebGPU / DirectML 在长曲多块推理中偶发驱动/Buffer 失效时，自动释放损坏会话并切 CPU 续跑，避免 500 降级回 dsp-v3
      if (this.providers[0] !== 'cpu') {
        const brokenProvider = this.providers[0]
        const msg = err instanceof Error ? err.message : String(err)
        return fallbackToCpuAndRetry(`${brokenProvider} runtime error (${msg.slice(0, 120)}); switched to cpu`)
      }
      throw err
    }
  }

  /**
   * 滑窗 4 分轨推理并流式下混为 4 条单声道 Float32Array
   */
  async separateToMonoStems(
    stereo: StereoPCM,
    onProgress?: (ratio: number) => void,
  ): Promise<MonoStems> {
    // 进入推理前立即取消可能挂起的空闲释放定时器，防止推理中途销毁 Session
    this.clearIdleTimer()

    const totalSamples = Math.min(stereo.left.length, stereo.right.length)
    const segLen = this.segmentSamples
    const drums = new Float32Array(totalSamples)
    const bass = new Float32Array(totalSamples)
    const other = new Float32Array(totalSamples)
    const vocals = new Float32Array(totalSamples)

    if (totalSamples === 0) {
      this.scheduleIdleRelease()
      return { drums, bass, other, vocals, sampleRate: stereo.sampleRate }
    }

    const weightSum = new Float32Array(totalSamples)
    const stride = Math.max(1, Math.floor(segLen * (1 - this.overlap)))
    const fadeLen = Math.min(segLen >> 1, segLen - stride)

    // 预计算余弦平方淡入窗（fadeIn[i] + fadeIn[fadeLen - 1 - i] === 1）
    const fadeIn = new Float32Array(fadeLen)
    for (let i = 0; i < fadeLen; i++) {
      fadeIn[i] = 0.5 - 0.5 * Math.cos((Math.PI * (i + 0.5)) / fadeLen)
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
        const hasPrev = idx > 0
        const hasNext = idx < starts.length - 1

        chunkInput.fill(0)
        chunkInput.set(stereo.left.subarray(start, start + validLen), 0)
        chunkInput.set(stereo.right.subarray(start, start + validLen), segLen)

        const { data: out, dispose } = await this.runChunk(chunkInput)
        try {
          for (let i = 0; i < validLen; i++) {
            let w = 1
            if (hasPrev && i < fadeLen) {
              w = fadeIn[i]
            } else if (hasNext && i >= segLen - fadeLen) {
              w = fadeIn[segLen - 1 - i]
            }
            const dst = start + i
            weightSum[dst] += w
            for (let stemIdx = 0; stemIdx < 4; stemIdx++) {
              const base = stemIdx * stemStride
              const monoVal = (out[base + i] + out[base + segLen + i]) * 0.5
              stemTargets[stemIdx][dst] += monoVal * w
            }
          }
        } finally {
          dispose()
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
