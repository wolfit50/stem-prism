import fs from 'node:fs'
import type { ExecutionProviderChoice } from '../types.js'

export interface OrtTensorLike {
  data: Float32Array
  dispose?: () => void
}

export interface OrtSessionOptions {
  executionProviders?: string[]
  enableMemPattern?: boolean
  executionMode?: 'sequential' | 'parallel'
}

export interface OrtSessionLike {
  inputNames: readonly string[]
  outputNames: readonly string[]
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensorLike>>
  release(): Promise<void>
}

export interface OrtModuleLike {
  Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => OrtTensorLike
  InferenceSession: {
    create(modelPath: string, options?: OrtSessionOptions): Promise<OrtSessionLike>
  }
}

/** 标记模型文件缺失或依赖缺失等非硬件故障，避免误将加速后端永久降级为 CPU */
export class NonRetryableOrtError extends Error {}

export function parseFiniteEnv(raw: string | undefined, fallback: number): number {
  if (raw === undefined || raw.trim() === '') return fallback
  const parsed = Number(raw)
  return Number.isFinite(parsed) ? parsed : fallback
}

/**
 * 抽样校验分轨输出数值合法性：正常 [-1, 1] 归一化音频分轨后峰值通常 < 3.0，
 * 若硬件加速后端产生 NaN/Infinity 或幅值爆炸（> maxAbs），立即判定为异常。
 */
export function isOutputNumericallySane(data: Float32Array, maxAbs = 10.0): boolean {
  const step = Math.max(1, Math.floor(data.length / 4096))
  for (let i = 0; i < data.length; i += step) {
    const v = data[i]
    if (!Number.isFinite(v) || Math.abs(v) > maxAbs) {
      return false
    }
  }
  return true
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
 * 共享 ONNX Runtime 会话宿主：
 * 统一管理懒加载、WebGPU/DirectML 显存安全参数、空闲定时释放与异常降级 CPU。
 */
export class OrtSessionHost {
  readonly modelPath: string
  readonly idleReleaseMs: number
  private readonly modelLabel: string
  private providers: string[]
  private fallbackReason: string | null = null
  private ortModule: OrtModuleLike | null = null
  private session: OrtSessionLike | null = null
  private idleTimer: ReturnType<typeof setTimeout> | null = null

  constructor(options: {
    modelLabel: string
    modelPath: string
    providers: string[]
    idleReleaseMs: number
  }) {
    this.modelLabel = options.modelLabel
    this.modelPath = options.modelPath
    this.providers = [...options.providers]
    this.idleReleaseMs = options.idleReleaseMs
  }

  get primaryProvider(): string {
    return this.providers[0]
  }

  get currentProviders(): string[] {
    return this.providers
  }

  get isLoaded(): boolean {
    return Boolean(this.session)
  }

  get currentFallbackReason(): string | null {
    return this.fallbackReason
  }

  clearIdleTimer(): void {
    if (this.idleTimer) {
      clearTimeout(this.idleTimer)
      this.idleTimer = null
    }
  }

  scheduleIdleRelease(onRelease: () => Promise<void> = () => this.release()): void {
    this.clearIdleTimer()
    if (this.idleReleaseMs <= 0) return
    this.idleTimer = setTimeout(() => {
      void onRelease()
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

  switchToCpu(reason: string): void {
    this.providers = ['cpu']
    this.fallbackReason = reason
  }

  async ensureSession(): Promise<{ ort: OrtModuleLike; session: OrtSessionLike }> {
    if (!fs.existsSync(this.modelPath)) {
      throw new NonRetryableOrtError(`${this.modelLabel} ONNX model not found at ${this.modelPath}`)
    }
    if (!this.ortModule) {
      try {
        this.ortModule = (await import('onnxruntime-node')) as unknown as OrtModuleLike
      } catch (err) {
        throw new NonRetryableOrtError(
          `onnxruntime-node is not installed or failed to load: ${err instanceof Error ? err.message : String(err)}`,
        )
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
}
