import fs from 'node:fs'
import path from 'node:path'
import { createFftWorkspace, fftInPlace, ifftInPlace, type FftWorkspace } from '../dsp/dsp-fft.js'
import type { ExecutionProviderChoice, IStemSeparator, MonoStems, StemSeparatorStatus, StereoPCM } from '../types.js'
import {
  NonRetryableOrtError,
  OrtSessionHost,
  isOutputNumericallySane,
  parseFiniteEnv,
  resolveExecutionProviders,
} from './ort-session-host.js'

/** SCNet Tran core ONNX (2.75s 固定窗口) 精确参数，源自 scnet_tran.yaml 与 torch.stft 默认约定 */
export const SCNET_TRAN_N_FFT = 4096
export const SCNET_TRAN_HOP_LENGTH = 1024
export const SCNET_TRAN_FREQS = SCNET_TRAN_N_FFT / 2 + 1 // 2049
export const SCNET_TRAN_FRAMES = 120
export const SCNET_TRAN_CHUNK_SAMPLES = 121_275 // 2.75s @ 44.1kHz
export const SCNET_TRAN_PADDED_SAMPLES = (SCNET_TRAN_FRAMES - 1) * SCNET_TRAN_HOP_LENGTH // 121_856

/** 单段频谱推理回调：输入 [1, 4, F, T]（L_re, L_im, R_re, R_im），输出 [8, F, T, 2]（drums/bass/other/vocals 各 L/R） */
export type SpecChunkRunner = (spec: Float32Array, freqs: number, frames: number) => Promise<Float32Array>

export interface ScnetTranSeparatorOptions {
  modelPath?: string
  provider?: ExecutionProviderChoice
  overlap?: number
  idleReleaseMs?: number
  /** 以下参数允许单元测试传入更小 FFT/分片尺寸加速验证，生产默认严格对齐 scnet-tran-core-2.75s-v1.onnx */
  nFft?: number
  hopLength?: number
  chunkSamples?: number
  frames?: number
  customSpecRunner?: SpecChunkRunner
}

/**
 * 与 PyTorch F.pad(..., mode='reflect') 一致的边界反射索引；
 * 当音频极短（len <= pad）时自动折叠反射，确保永不越界。
 */
export function reflectIndex(idx: number, len: number): number {
  if (len <= 1) return 0
  let i = idx
  while (i < 0 || i >= len) {
    if (i < 0) {
      i = -i
    } else {
      i = 2 * len - 2 - i
    }
  }
  return i
}

export function reflectPad1D(src: Float32Array, pad: number, dst?: Float32Array): Float32Array {
  const len = src.length
  const out = dst && dst.length === len + 2 * pad ? dst : new Float32Array(len + 2 * pad)
  for (let i = 0; i < pad; i++) {
    out[i] = src[reflectIndex(-(pad - i), len)]
  }
  out.set(src, pad)
  for (let i = 0; i < pad; i++) {
    out[pad + len + i] = src[reflectIndex(len + i, len)]
  }
  return out
}

/**
 * 计算矩形窗 + center=true + normalized=true 的单声道复数 STFT，并直接写入目标平面 [rePlane, imPlane]
 */
export function stftChannelInto(
  samples: Float32Array,
  ws: FftWorkspace,
  hopLength: number,
  frames: number,
  paddedScratch: Float32Array,
  outSpec: Float32Array,
  reOffset: number,
  imOffset: number,
): void {
  const nFft = ws.size
  const half = nFft >> 1
  const freqs = half + 1
  const invSqrtN = 1 / Math.sqrt(nFft)

  reflectPad1D(samples, half, paddedScratch)

  for (let t = 0; t < frames; t++) {
    const off = t * hopLength
    for (let i = 0; i < nFft; i++) {
      ws.re[i] = paddedScratch[off + i]
      ws.im[i] = 0
    }
    fftInPlace(ws)
    for (let f = 0; f < freqs; f++) {
      const idx = f * frames + t
      outSpec[reOffset + idx] = ws.re[f] * invSqrtN
      outSpec[imOffset + idx] = ws.im[f] * invSqrtN
    }
  }
}

/**
 * 预计算矩形窗 iSTFT 重叠包络倒数（去除前后 nFft/2 center padding，保留有效 chunkSamples 长度）
 */
export function buildRectIstftInvEnvelope(
  nFft: number,
  hopLength: number,
  frames: number,
  validSamples: number,
): Float32Array {
  const half = nFft >> 1
  const totalLen = (frames - 1) * hopLength + nFft
  const env = new Float32Array(totalLen)
  for (let t = 0; t < frames; t++) {
    const off = t * hopLength
    for (let i = 0; i < nFft; i++) {
      env[off + i] += 1
    }
  }
  const invEnv = new Float32Array(validSamples)
  for (let i = 0; i < validSamples; i++) {
    const e = env[half + i]
    invEnv[i] = e > 0 ? 1 / e : 0
  }
  return invEnv
}

/**
 * 将单条分轨的左右声道复数谱先求平均再执行 iSTFT，等价于 (iSTFT(L) + iSTFT(R)) / 2 但计算量减半
 */
export function istftMonoStemFromStereoSpec(
  outSpec: Float32Array,
  stemIdx: number,
  ws: FftWorkspace,
  hopLength: number,
  frames: number,
  invEnv: Float32Array,
  accScratch: Float32Array,
  dstMono: Float32Array,
): void {
  const nFft = ws.size
  const half = nFft >> 1
  const freqs = half + 1
  const sqrtN = Math.sqrt(nFft)
  const chStride = freqs * frames * 2
  const leftBase = stemIdx * 2 * chStride
  const rightBase = leftBase + chStride

  accScratch.fill(0)

  for (let t = 0; t < frames; t++) {
    for (let f = 0; f < freqs; f++) {
      const rel = (f * frames + t) * 2
      const lIdx = leftBase + rel
      const rIdx = rightBase + rel
      ws.re[f] = (outSpec[lIdx] + outSpec[rIdx]) * 0.5 * sqrtN
      ws.im[f] = (outSpec[lIdx + 1] + outSpec[rIdx + 1]) * 0.5 * sqrtN
    }
    for (let f = 1; f < half; f++) {
      ws.re[nFft - f] = ws.re[f]
      ws.im[nFft - f] = -ws.im[f]
    }
    ifftInPlace(ws)
    const off = t * hopLength
    for (let i = 0; i < nFft; i++) {
      accScratch[off + i] += ws.re[i]
    }
  }

  for (let i = 0; i < invEnv.length; i++) {
    dstMono[i] = accScratch[half + i] * invEnv[i]
  }
}

interface ScnetScratchBuffers {
  fftWs: FftWorkspace
  istftInvEnv: Float32Array
  stftPadScratch: Float32Array
  istftAccScratch: Float32Array
}

/**
 * SCNet Tran ONNX 4 分轨推理引擎（无 LSTM，纯 Transformer 核心 + 矩阵化内部 FFT）：
 * - 严格匹配 torch.stft(n_fft=4096, hop_length=1024, window=None, center=True, normalized=True)
 * - 2.75s 固定窗口 reflect 边界填充 + 线性淡入淡出 Overlap-Add
 * - 复用 OrtSessionHost，FFT 缓冲延迟到首次推理时分配
 */
export class ScnetTranSeparator implements IStemSeparator {
  private readonly ortHost: OrtSessionHost
  private readonly overlap: number
  private readonly nFft: number
  private readonly hopLength: number
  private readonly freqs: number
  private readonly frames: number
  private readonly chunkSamples: number
  private readonly paddedChunkSamples: number
  private readonly customSpecRunner?: SpecChunkRunner
  private scratch: ScnetScratchBuffers | null = null

  constructor(options: ScnetTranSeparatorOptions = {}) {
    const rawModelPath =
      options.modelPath?.trim() ||
      process.env.SCNET_TRAN_MODEL_PATH?.trim() ||
      './models/scnet-tran-core-2.75s-v1.onnx'
    const rawProvider = (
      options.provider ??
      (process.env.SCNET_TRAN_EXECUTION_PROVIDER?.trim() as ExecutionProviderChoice | undefined) ??
      'auto'
    )
    const rawOverlap = options.overlap ?? parseFiniteEnv(process.env.SCNET_TRAN_OVERLAP, 0.5)
    this.overlap = Math.min(0.5, Math.max(0.1, Number.isFinite(rawOverlap) ? rawOverlap : 0.5))
    const rawIdleMs = options.idleReleaseMs ?? parseFiniteEnv(process.env.SCNET_TRAN_IDLE_RELEASE_MS, 120_000)
    const idleReleaseMs = Math.max(0, Number.isFinite(rawIdleMs) ? rawIdleMs : 120_000)

    this.ortHost = new OrtSessionHost({
      modelLabel: 'SCNet Tran',
      modelPath: path.resolve(rawModelPath),
      providers: resolveExecutionProviders(rawProvider),
      idleReleaseMs,
    })

    this.nFft = options.nFft ?? SCNET_TRAN_N_FFT
    this.hopLength = options.hopLength ?? SCNET_TRAN_HOP_LENGTH
    this.freqs = (this.nFft >> 1) + 1
    this.chunkSamples = options.chunkSamples ?? SCNET_TRAN_CHUNK_SAMPLES
    this.frames = options.frames ?? SCNET_TRAN_FRAMES
    this.paddedChunkSamples = (this.frames - 1) * this.hopLength
    if (this.paddedChunkSamples < this.chunkSamples) {
      throw new Error(
        `Invalid SCNet Tran geometry: paddedChunkSamples (${this.paddedChunkSamples}) < chunkSamples (${this.chunkSamples})`,
      )
    }

    this.customSpecRunner = options.customSpecRunner
  }

  private ensureScratch(): ScnetScratchBuffers {
    if (!this.scratch) {
      this.scratch = {
        fftWs: createFftWorkspace(this.nFft),
        istftInvEnv: buildRectIstftInvEnvelope(this.nFft, this.hopLength, this.frames, this.chunkSamples),
        stftPadScratch: new Float32Array(this.paddedChunkSamples + this.nFft),
        istftAccScratch: new Float32Array((this.frames - 1) * this.hopLength + this.nFft),
      }
    }
    return this.scratch
  }

  getStatus(): StemSeparatorStatus {
    const modelReady = Boolean(this.customSpecRunner) || fs.existsSync(this.ortHost.modelPath)
    const fallbackReason = this.ortHost.currentFallbackReason
    return {
      id: 'scnet-tran',
      model: path.basename(this.ortHost.modelPath),
      modelPath: this.ortHost.modelPath,
      modelReady,
      provider: this.ortHost.primaryProvider,
      providers: this.ortHost.currentProviders,
      sessionLoaded: this.ortHost.isLoaded,
      overlap: this.overlap,
      idleReleaseMs: this.ortHost.idleReleaseMs,
      ...(fallbackReason ? { fallbackReason } : {}),
    }
  }

  async release(): Promise<void> {
    await this.ortHost.release()
  }

  private async runSpecChunk(
    specInput: Float32Array,
    scratch: ScnetScratchBuffers,
    monoOutStems: [Float32Array, Float32Array, Float32Array, Float32Array],
  ): Promise<void> {
    const expectedOutLen = 8 * this.freqs * this.frames * 2

    const executeAndReconstruct = async (): Promise<void> => {
      let data: Float32Array
      let dispose = () => {}

      if (this.customSpecRunner) {
        data = await this.customSpecRunner(specInput, this.freqs, this.frames)
      } else {
        const { ort, session } = await this.ortHost.ensureSession()
        const inputName = session.inputNames[0]
        const outputName = session.outputNames[0]
        const inputTensor = new ort.Tensor('float32', specInput, [1, 4, this.freqs, this.frames])
        try {
          const results = await session.run({ [inputName]: inputTensor })
          const outTensor = results[outputName]
          const out = outTensor?.data
          if (!out || out.length < expectedOutLen) {
            outTensor?.dispose?.()
            throw new Error(`Unexpected SCNet Tran output shape (expected >= ${expectedOutLen} floats, got ${out?.length ?? 0})`)
          }
          data = out
          dispose = () => {
            outTensor.dispose?.()
          }
        } finally {
          inputTensor.dispose?.()
        }
      }

      try {
        const checkHardwareSanity = this.ortHost.primaryProvider !== 'cpu'
        // 仅在非 CPU 硬件后端校验数值健康，与 HTDemucs 策略保持一致，避免 CPU 模式因高电平音频误报 500
        if (checkHardwareSanity && !isOutputNumericallySane(data, 1e4)) {
          throw new NumericalOverflowError('non-finite or exploded spectrogram')
        }
        for (let stemIdx = 0; stemIdx < 4; stemIdx++) {
          istftMonoStemFromStereoSpec(
            data,
            stemIdx,
            scratch.fftWs,
            this.hopLength,
            this.frames,
            scratch.istftInvEnv,
            scratch.istftAccScratch,
            monoOutStems[stemIdx],
          )
          if (checkHardwareSanity && !isOutputNumericallySane(monoOutStems[stemIdx], 10.0)) {
            throw new NumericalOverflowError('reconstructed waveform overflow')
          }
        }
      } finally {
        dispose()
      }
    }

    const fallbackToCpuAndRetry = async (reason: string): Promise<void> => {
      await this.release()
      this.ortHost.switchToCpu(reason)
      await executeAndReconstruct()
    }

    try {
      await executeAndReconstruct()
    } catch (err) {
      if (err instanceof NonRetryableOrtError) {
        throw err
      }
      if (this.ortHost.primaryProvider !== 'cpu') {
        const brokenProvider = this.ortHost.primaryProvider
        if (err instanceof NumericalOverflowError) {
          return fallbackToCpuAndRetry(`${brokenProvider} numerical overflow detected; switched to cpu`)
        }
        const msg = err instanceof Error ? err.message : String(err)
        return fallbackToCpuAndRetry(`${brokenProvider} runtime error (${msg.slice(0, 120)}); switched to cpu`)
      }
      throw err
    }
  }

  async separateToMonoStems(
    stereo: StereoPCM,
    onProgress?: (ratio: number) => void,
  ): Promise<MonoStems> {
    this.ortHost.clearIdleTimer()

    const totalSamples = Math.min(stereo.left.length, stereo.right.length)
    if (totalSamples === 0) {
      this.ortHost.scheduleIdleRelease(() => this.release())
      return {
        drums: new Float32Array(0),
        bass: new Float32Array(0),
        other: new Float32Array(0),
        vocals: new Float32Array(0),
        sampleRate: stereo.sampleRate,
      }
    }

    const scratch = this.ensureScratch()
    const chunk = this.chunkSamples
    const step = Math.max(1, Math.floor(chunk * (1 - this.overlap)))
    const borderPad = chunk - step
    const fadeLen = Math.min(Math.floor(chunk / 10), Math.floor(chunk / 2), borderPad)

    const leftSrc = stereo.left.subarray(0, totalSamples)
    const rightSrc = stereo.right.subarray(0, totalSamples)
    const paddedLeft = reflectPad1D(leftSrc, borderPad)
    const paddedRight = reflectPad1D(rightSrc, borderPad)
    const paddedTotal = paddedLeft.length

    const accDrums = new Float32Array(paddedTotal)
    const accBass = new Float32Array(paddedTotal)
    const accOther = new Float32Array(paddedTotal)
    const accVocals = new Float32Array(paddedTotal)
    const weightSum = new Float32Array(paddedTotal)
    const accTargets = [accDrums, accBass, accOther, accVocals]

    const starts: number[] = []
    for (let s = 0; s < paddedTotal; s += step) {
      starts.push(s)
      if (s + chunk >= paddedTotal) break
    }

    const chunkLeft = new Float32Array(this.paddedChunkSamples)
    const chunkRight = new Float32Array(this.paddedChunkSamples)
    const planeSize = this.freqs * this.frames
    const specInput = new Float32Array(4 * planeSize)
    const monoChunkStems: [Float32Array, Float32Array, Float32Array, Float32Array] = [
      new Float32Array(chunk),
      new Float32Array(chunk),
      new Float32Array(chunk),
      new Float32Array(chunk),
    ]

    try {
      for (let idx = 0; idx < starts.length; idx++) {
        const start = starts[idx]
        const validLen = Math.min(chunk, paddedTotal - start)
        const hasPrev = idx > 0
        const hasNext = idx < starts.length - 1

        chunkLeft.fill(0)
        chunkRight.fill(0)
        chunkLeft.set(paddedLeft.subarray(start, start + validLen), 0)
        chunkRight.set(paddedRight.subarray(start, start + validLen), 0)

        stftChannelInto(chunkLeft, scratch.fftWs, this.hopLength, this.frames, scratch.stftPadScratch, specInput, 0, planeSize)
        stftChannelInto(
          chunkRight,
          scratch.fftWs,
          this.hopLength,
          this.frames,
          scratch.stftPadScratch,
          specInput,
          2 * planeSize,
          3 * planeSize,
        )

        await this.runSpecChunk(specInput, scratch, monoChunkStems)

        for (let i = 0; i < validLen; i++) {
          let w = 1
          if (hasPrev && fadeLen > 0 && i < fadeLen) {
            w = (i + 0.5) / fadeLen
          } else if (hasNext && fadeLen > 0 && i >= chunk - fadeLen) {
            w = (chunk - 1 - i + 0.5) / fadeLen
          }
          const dst = start + i
          weightSum[dst] += w
          for (let stemIdx = 0; stemIdx < 4; stemIdx++) {
            accTargets[stemIdx][dst] += monoChunkStems[stemIdx][i] * w
          }
        }

        onProgress?.((idx + 1) / starts.length)
      }

      const drums = new Float32Array(totalSamples)
      const bass = new Float32Array(totalSamples)
      const other = new Float32Array(totalSamples)
      const vocals = new Float32Array(totalSamples)

      for (let i = 0; i < totalSamples; i++) {
        const srcIdx = borderPad + i
        const w = weightSum[srcIdx]
        if (w > 1e-6) {
          const invW = 1 / w
          drums[i] = accDrums[srcIdx] * invW
          bass[i] = accBass[srcIdx] * invW
          other[i] = accOther[srcIdx] * invW
          vocals[i] = accVocals[srcIdx] * invW
        }
      }

      return { drums, bass, other, vocals, sampleRate: stereo.sampleRate }
    } finally {
      this.ortHost.scheduleIdleRelease(() => this.release())
    }
  }
}

class NumericalOverflowError extends Error {}
