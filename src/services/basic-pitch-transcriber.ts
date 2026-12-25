import fs from 'node:fs'
import path from 'node:path'
import type { OtherNote } from '../types.js'

/**
 * Spotify Basic Pitch (ICASSP 2022, nmp.onnx) 轻量复音乐器转录服务
 *
 * 用途：对 HTDemucs 分离出的 other 单声道轨（钢琴、吉他、合成器等）进行 88 键复音 MIDI 转录，
 *       经 Top-Line 主旋律折叠与低八度防跳过滤后，输出可供音游谱面直接消费的 OtherNote[]。
 * 输入：other 单声道 Float32Array 与采样率（如 44100Hz）
 * 输出：按时间升序排列的 OtherNote[]（模型未启用或缺失时返回空数组）
 * 依赖：onnxruntime-node（固定 CPU 后端，225 KB 模型整首 4.5 分钟仅 ~1.9s，不占显存）
 */

export const BASIC_PITCH_SAMPLE_RATE = 22050
export const BASIC_PITCH_WINDOW_SAMPLES = 43844 // 2 * 22050 - 256
export const BASIC_PITCH_FFT_HOP = 256
export const BASIC_PITCH_FRAMES_PER_WINDOW = 172
export const BASIC_PITCH_OVERLAP_FRAMES = 30
export const BASIC_PITCH_HALF_OVERLAP_FRAMES = BASIC_PITCH_OVERLAP_FRAMES >> 1 // 15
export const BASIC_PITCH_VALID_FRAMES_PER_WINDOW =
  BASIC_PITCH_FRAMES_PER_WINDOW - BASIC_PITCH_OVERLAP_FRAMES // 142
export const BASIC_PITCH_MIDI_OFFSET = 21 // A0
export const BASIC_PITCH_NUM_KEYS = 88

const FRAME_SEC = BASIC_PITCH_FFT_HOP / BASIC_PITCH_SAMPLE_RATE
const OVERLAP_SAMPLES = BASIC_PITCH_OVERLAP_FRAMES * BASIC_PITCH_FFT_HOP // 7680
const HOP_SAMPLES = BASIC_PITCH_WINDOW_SAMPLES - OVERLAP_SAMPLES // 36164

const MIN_MELODIC_MIDI = 40 // E2
const MAX_MELODIC_MIDI = 96 // C7
const DEFAULT_ONSET_THRESHOLD = 0.65
const DEFAULT_FRAME_THRESHOLD = 0.40
const DEFAULT_MIN_NOTE_DURATION_SEC = 0.10
const DEFAULT_ENERGY_TOLERANCE_FRAMES = 11
const DEFAULT_MAX_NOTES = 1400

export interface BasicPitchWindowResult {
  /** 帧激活概率矩阵，展平为 [172 * 88] */
  frames: Float32Array
  /** 起音尖峰概率矩阵，展平为 [172 * 88] */
  onsets: Float32Array
}

export type BasicPitchWindowRunner = (
  windowSamples: Float32Array,
) => Promise<BasicPitchWindowResult>

export interface BasicPitchOptions {
  modelPath?: string
  enabled?: boolean
  onsetThreshold?: number
  frameThreshold?: number
  minNoteDurationSec?: number
  maxNotes?: number
  /** 可选自定义窗口推理器（用于单元测试，避免依赖本地模型文件） */
  customRunner?: BasicPitchWindowRunner
}

interface OrtTensorLike {
  data: Float32Array
  dims?: readonly number[]
  dispose?: () => void
}

interface OrtOutputMetadataLike {
  name: string
  shape?: readonly (number | string)[]
}

interface OrtSessionLike {
  inputNames: readonly string[]
  outputNames: readonly string[]
  outputMetadata?: readonly OrtOutputMetadataLike[]
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensorLike>>
  release(): Promise<void>
}

interface OrtModuleLike {
  Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => OrtTensorLike
  InferenceSession: {
    create(modelPath: string, options?: { executionProviders?: string[] }): Promise<OrtSessionLike>
  }
}

function parseEnabledEnv(raw: string | undefined, fallback: boolean): boolean {
  if (raw === undefined || raw.trim() === '') return fallback
  const normalized = raw.trim().toLowerCase()
  return !['0', 'false', 'off', 'no'].includes(normalized)
}

/**
 * 将任意采样率（常见 44100Hz）重采样至 22050Hz 单声道
 */
export function resampleToBasicPitchRate(samples: Float32Array, sampleRate: number): Float32Array {
  if (samples.length === 0 || sampleRate <= 0) return new Float32Array(0)
  if (sampleRate === BASIC_PITCH_SAMPLE_RATE) return samples

  // 44100Hz -> 22050Hz 走精确 2x 均值降采样
  if (sampleRate === BASIC_PITCH_SAMPLE_RATE * 2) {
    const outLen = samples.length >> 1
    const out = new Float32Array(outLen)
    for (let i = 0; i < outLen; i++) {
      out[i] = (samples[i << 1] + samples[(i << 1) | 1]) * 0.5
    }
    return out
  }

  // 其他采样率使用线性插值重采样
  const ratio = sampleRate / BASIC_PITCH_SAMPLE_RATE
  const outLen = Math.max(1, Math.floor(samples.length / ratio))
  const out = new Float32Array(outLen)
  for (let i = 0; i < outLen; i++) {
    const srcIdx = i * ratio
    const lo = Math.floor(srcIdx)
    const hi = Math.min(samples.length - 1, lo + 1)
    const frac = srcIdx - lo
    out[i] = samples[lo] * (1 - frac) + samples[hi] * frac
  }
  return out
}

/**
 * 将拼接后的全曲帧激活矩阵与起音矩阵解码为复音音符列表（移植自官方 output_to_notes_polyphonic）
 */
export function decodePolyphonicNotes(
  framesMat: Float32Array,
  onsetsMat: Float32Array,
  totalFrames: number,
  options: {
    onsetThreshold?: number
    frameThreshold?: number
    minNoteDurationSec?: number
  } = {},
): OtherNote[] {
  if (totalFrames < 3) return []
  const onsetThreshold = options.onsetThreshold ?? DEFAULT_ONSET_THRESHOLD
  const frameThreshold = options.frameThreshold ?? DEFAULT_FRAME_THRESHOLD
  const minNoteDurationSec = options.minNoteDurationSec ?? DEFAULT_MIN_NOTE_DURATION_SEC
  const minFrames = Math.max(1, Math.round(minNoteDurationSec / FRAME_SEC))
  const remaining = new Float32Array(framesMat)
  const events: OtherNote[] = []

  // 收集所有局部起音尖峰并按时间倒序解码（防止后发音吞掉前音的能量尾部）
  const peaks: Array<{ f: number; k: number; v: number }> = []
  for (let f = 1; f < totalFrames - 1; f++) {
    const base = f * BASIC_PITCH_NUM_KEYS
    for (let k = 0; k < BASIC_PITCH_NUM_KEYS; k++) {
      const v = onsetsMat[base + k]
      if (
        v >= onsetThreshold &&
        v > onsetsMat[(f - 1) * BASIC_PITCH_NUM_KEYS + k] &&
        v >= onsetsMat[(f + 1) * BASIC_PITCH_NUM_KEYS + k]
      ) {
        peaks.push({ f, k, v })
      }
    }
  }
  peaks.sort((a, b) => (b.f !== a.f ? b.f - a.f : b.v - a.v))

  for (const { f: startF, k, v: onsetVal } of peaks) {
    let endF = startF + 1
    let belowCount = 0
    let maxAmp = onsetVal

    while (endF < totalFrames && belowCount < DEFAULT_ENERGY_TOLERANCE_FRAMES) {
      const val = remaining[endF * BASIC_PITCH_NUM_KEYS + k]
      if (val < frameThreshold) {
        belowCount++
      } else {
        belowCount = 0
        if (val > maxAmp) maxAmp = val
      }
      endF++
    }
    endF -= belowCount
    if (endF - startF < minFrames) continue

    // 清除当前键与相邻半音的已消费帧能量，抑制半音漏声重复触发
    for (let t = startF; t < endF; t++) {
      const row = t * BASIC_PITCH_NUM_KEYS
      remaining[row + k] = 0
      if (k > 0) remaining[row + k - 1] = 0
      if (k < BASIC_PITCH_NUM_KEYS - 1) remaining[row + k + 1] = 0
    }

    events.push({
      time: Math.round(startF * FRAME_SEC * 1000) / 1000,
      duration: Math.round((endF - startF) * FRAME_SEC * 1000) / 1000,
      midi: k + BASIC_PITCH_MIDI_OFFSET,
      velocity: Math.round(Math.min(1, maxAmp) * 1000) / 1000,
    })
  }

  events.sort((a, b) => (a.time !== b.time ? a.time - b.time : b.midi - a.midi))
  return events
}

/**
 * 音游专用 Top-Line 主旋律折叠 + 低八度伴奏防跳过滤 + 数量上限保护：
 * - 35ms 同拍窗口内选取最高旋律权重音符，并将 >=3 半音的高置信伴音标记为 chord: true
 * - 过滤紧跟在明亮主奏音符（>= C4）后 120ms 内的低八度共鸣残余（< C3），避免 4K 阶梯异常回跳
 */
export function collapseOtherNotesForRhythmGame(
  rawNotes: OtherNote[],
  maxNotes = DEFAULT_MAX_NOTES,
): OtherNote[] {
  if (rawNotes.length === 0) return []
  const sorted = [...rawNotes].sort((a, b) => (a.time !== b.time ? a.time - b.time : b.midi - a.midi))

  const topLine: OtherNote[] = []
  let i = 0
  while (i < sorted.length) {
    const group: OtherNote[] = [sorted[i]]
    let j = i + 1
    while (j < sorted.length && sorted[j].time - sorted[i].time <= 0.035) {
      group.push(sorted[j])
      j++
    }

    const melodic = group.filter((n) => n.midi >= MIN_MELODIC_MIDI && n.midi <= MAX_MELODIC_MIDI)
    if (melodic.length > 0) {
      melodic.sort((a, b) => b.midi * 0.015 + b.velocity - (a.midi * 0.015 + a.velocity))
      const top = melodic[0]
      const hasChord = melodic.some((n) => Math.abs(n.midi - top.midi) >= 3 && n.velocity >= 0.50)
      topLine.push({
        time: top.time,
        duration: top.duration,
        midi: top.midi,
        velocity: top.velocity,
        ...(hasChord ? { chord: true } : {}),
      })
    }
    i = j
  }

  // 低八度伴奏残余过滤：刚弹完明亮高音主旋律（>= C4/60）后 120ms 内出现的低八度根音（< C3/48）剔除
  const smoothed: OtherNote[] = []
  let lastBrightLeadTime = -Infinity
  for (const n of topLine) {
    if (n.midi < 48 && n.time - lastBrightLeadTime <= 0.12) {
      continue
    }
    smoothed.push(n)
    if (n.midi >= 60) {
      lastBrightLeadTime = n.time
    }
  }

  if (smoothed.length <= maxNotes) {
    return smoothed
  }

  // 极端长曲体积保护：按置信度保留前 maxNotes 条再恢复时间升序
  return [...smoothed]
    .sort((a, b) => b.velocity - a.velocity)
    .slice(0, maxNotes)
    .sort((a, b) => a.time - b.time)
}

/**
 * 根据时间连续性判定两个 [172, 88] 输出张量中谁是帧激活（连续性高）谁是起音（尖峰稀疏）
 */
function measureTemporalContinuity(chunks: Float32Array[]): number {
  let active = 0
  let consec = 0
  const limit = Math.min(chunks.length, 24)
  for (let c = 0; c < limit; c++) {
    const ch = chunks[c]
    for (let f = 1; f < BASIC_PITCH_FRAMES_PER_WINDOW; f++) {
      const curBase = f * BASIC_PITCH_NUM_KEYS
      const prevBase = (f - 1) * BASIC_PITCH_NUM_KEYS
      for (let k = 0; k < BASIC_PITCH_NUM_KEYS; k++) {
        if (ch[curBase + k] > 0.3) {
          active++
          if (ch[prevBase + k] > 0.3) consec++
        }
      }
    }
  }
  return active > 0 ? consec / active : 0
}

export class BasicPitchTranscriber {
  private readonly modelPath: string
  private readonly enabled: boolean
  private readonly onsetThreshold: number
  private readonly frameThreshold: number
  private readonly minNoteDurationSec: number
  private readonly maxNotes: number
  private readonly customRunner?: BasicPitchWindowRunner

  private ortModule: OrtModuleLike | null = null
  private session: OrtSessionLike | null = null
  private noteOutName: string | null = null
  private onsetOutName: string | null = null
  private outputsVerified = false

  constructor(options: BasicPitchOptions = {}) {
    const rawPath =
      options.modelPath?.trim() ||
      process.env.BASIC_PITCH_MODEL_PATH?.trim() ||
      './models/basic-pitch.onnx'
    this.modelPath = path.resolve(rawPath)
    this.enabled = options.enabled ?? parseEnabledEnv(process.env.BASIC_PITCH_ENABLED, true)
    this.onsetThreshold = options.onsetThreshold ?? DEFAULT_ONSET_THRESHOLD
    this.frameThreshold = options.frameThreshold ?? DEFAULT_FRAME_THRESHOLD
    this.minNoteDurationSec = options.minNoteDurationSec ?? DEFAULT_MIN_NOTE_DURATION_SEC
    this.maxNotes = options.maxNotes ?? DEFAULT_MAX_NOTES
    this.customRunner = options.customRunner
  }

  isReady(): boolean {
    if (!this.enabled) return false
    return Boolean(this.customRunner) || fs.existsSync(this.modelPath)
  }

  getStatus() {
    return {
      enabled: this.enabled,
      ready: this.isReady(),
      model: path.basename(this.modelPath),
      sessionLoaded: Boolean(this.session),
    }
  }

  async release(): Promise<void> {
    if (this.session) {
      const s = this.session
      this.session = null
      this.noteOutName = null
      this.onsetOutName = null
      this.outputsVerified = false
      await s.release()
    }
  }

  private async ensureSession(): Promise<{ ort: OrtModuleLike; session: OrtSessionLike }> {
    if (!this.ortModule) {
      this.ortModule = (await import('onnxruntime-node')) as unknown as OrtModuleLike
    }
    if (!this.session) {
      const created = await this.ortModule.InferenceSession.create(this.modelPath, {
        executionProviders: ['cpu'],
      })
      try {
        // 优先绑定官方 TensorFlow -> ONNX 导出名，其他导出版本按 shape[2] === 88 自动兜底
        const names = created.outputNames
        if (names.includes('StatefulPartitionedCall:1') && names.includes('StatefulPartitionedCall:2')) {
          this.noteOutName = 'StatefulPartitionedCall:1'
          this.onsetOutName = 'StatefulPartitionedCall:2'
          this.outputsVerified = true
        } else {
          const key88Outputs: string[] = []
          for (const meta of created.outputMetadata ?? []) {
            if (meta.shape?.[2] === BASIC_PITCH_NUM_KEYS) {
              key88Outputs.push(meta.name)
            }
          }
          if (key88Outputs.length < 2) {
            throw new Error(`Unexpected Basic Pitch ONNX outputs: ${names.join(', ')}`)
          }
          this.noteOutName = key88Outputs[0]
          this.onsetOutName = key88Outputs[1]
          this.outputsVerified = false
        }
        this.session = created
      } catch (err) {
        await created.release().catch(() => {})
        this.noteOutName = null
        this.onsetOutName = null
        this.outputsVerified = false
        throw err
      }
    }
    return { ort: this.ortModule, session: this.session }
  }

  /**
   * 对 other 单声道分轨执行复音转录并输出音游可用的 OtherNote[]
   */
  async transcribe(otherMono: Float32Array, rawSampleRate: number): Promise<OtherNote[]> {
    if (!this.isReady() || otherMono.length === 0 || rawSampleRate <= 0) {
      return []
    }

    const audio22k = resampleToBasicPitchRate(otherMono, rawSampleRate)
    if (audio22k.length === 0) return []

    // 官方前置补零半个重叠区，确保首帧时间轴严格对齐 0s
    const halfOverlapSamples = OVERLAP_SAMPLES >> 1
    const padded = new Float32Array(audio22k.length + halfOverlapSamples)
    padded.set(audio22k, halfOverlapSamples)

    const frameChunks: Float32Array[] = []
    const onsetChunks: Float32Array[] = []
    const windowBuf = new Float32Array(BASIC_PITCH_WINDOW_SAMPLES)

    if (this.customRunner) {
      for (let start = 0; start < padded.length; start += HOP_SAMPLES) {
        windowBuf.fill(0)
        const avail = Math.min(BASIC_PITCH_WINDOW_SAMPLES, padded.length - start)
        windowBuf.set(padded.subarray(start, start + avail), 0)
        const out = await this.customRunner(windowBuf.slice())
        frameChunks.push(out.frames)
        onsetChunks.push(out.onsets)
      }
    } else {
      const { ort, session } = await this.ensureSession()
      const inputName = session.inputNames[0]
      const noteName = this.noteOutName!
      const onsetName = this.onsetOutName!

      for (let start = 0; start < padded.length; start += HOP_SAMPLES) {
        windowBuf.fill(0)
        const avail = Math.min(BASIC_PITCH_WINDOW_SAMPLES, padded.length - start)
        windowBuf.set(padded.subarray(start, start + avail), 0)
        const inputTensor = new ort.Tensor('float32', windowBuf, [1, BASIC_PITCH_WINDOW_SAMPLES, 1])
        try {
          const results = await session.run({ [inputName]: inputTensor })
          try {
            frameChunks.push(new Float32Array(results[noteName].data))
            onsetChunks.push(new Float32Array(results[onsetName].data))
          } finally {
            for (const key of Object.keys(results)) {
              results[key]?.dispose?.()
            }
          }
        } finally {
          inputTensor.dispose?.()
        }
      }

      // 若使用非官方输出名，首次推理后依据时间连续性自校验并修正绑定
      if (!this.outputsVerified && frameChunks.length > 0) {
        const contFrames = measureTemporalContinuity(frameChunks)
        const contOnsets = measureTemporalContinuity(onsetChunks)
        if (contOnsets > contFrames) {
          this.noteOutName = onsetName
          this.onsetOutName = noteName
          const tmp = frameChunks.splice(0, frameChunks.length, ...onsetChunks)
          onsetChunks.splice(0, onsetChunks.length, ...tmp)
        }
        this.outputsVerified = true
      }
    }

    // 拼接所有有效帧（裁去每窗首尾各 15 帧重叠边）
    const totalDurationSec = audio22k.length / BASIC_PITCH_SAMPLE_RATE
    const totalFrames = Math.min(
      frameChunks.length * BASIC_PITCH_VALID_FRAMES_PER_WINDOW,
      Math.ceil(totalDurationSec / FRAME_SEC),
    )
    const framesMat = new Float32Array(totalFrames * BASIC_PITCH_NUM_KEYS)
    const onsetsMat = new Float32Array(totalFrames * BASIC_PITCH_NUM_KEYS)

    for (let w = 0; w < frameChunks.length; w++) {
      const dstBase = w * BASIC_PITCH_VALID_FRAMES_PER_WINDOW
      for (let f = 0; f < BASIC_PITCH_VALID_FRAMES_PER_WINDOW; f++) {
        const dstF = dstBase + f
        if (dstF >= totalFrames) break
        const srcF = BASIC_PITCH_HALF_OVERLAP_FRAMES + f
        framesMat.set(
          frameChunks[w].subarray(srcF * BASIC_PITCH_NUM_KEYS, (srcF + 1) * BASIC_PITCH_NUM_KEYS),
          dstF * BASIC_PITCH_NUM_KEYS,
        )
        onsetsMat.set(
          onsetChunks[w].subarray(srcF * BASIC_PITCH_NUM_KEYS, (srcF + 1) * BASIC_PITCH_NUM_KEYS),
          dstF * BASIC_PITCH_NUM_KEYS,
        )
      }
    }

    const rawNotes = decodePolyphonicNotes(framesMat, onsetsMat, totalFrames, {
      onsetThreshold: this.onsetThreshold,
      frameThreshold: this.frameThreshold,
      minNoteDurationSec: this.minNoteDurationSec,
    })
    return collapseOtherNotesForRhythmGame(rawNotes, this.maxNotes)
  }
}
