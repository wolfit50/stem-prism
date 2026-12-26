import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type { AnalysisResult, MonoStems, Segment, SegmentType, StereoPCM, VocalNote } from '../types.js'
import { extractVocalNotes } from './vocal-pitch-tracker.js'

export function quantileSorted(sorted: ArrayLike<number>, q: number): number {
  if (sorted.length === 0) return 0
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(q * (sorted.length - 1))))]
}

export function maxValue(arr: ArrayLike<number>, floor = -Infinity): number {
  let max = floor
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > max) max = arr[i]
  }
  return max
}

export function mixStereoToMono(stereo: StereoPCM): Float32Array {
  const len = Math.min(stereo.left.length, stereo.right.length)
  const mono = new Float32Array(len)
  for (let i = 0; i < len; i++) {
    mono[i] = (stereo.left[i] + stereo.right[i]) * 0.5
  }
  return mono
}

interface FftWorkspace {
  size: number
  hann: Float32Array
  bitRev: Uint16Array
  cosTable: Float32Array
  sinTable: Float32Array
  re: Float32Array
  im: Float32Array
}

interface SpectralFeatures {
  sampleRate: number
  hopSize: number
  rms: Float32Array
  fullFlux: Float32Array
  melodyFlux: Float32Array
  snareFlux: Float32Array
  pitchCentroids: number[]
  centroidWeights: Float64Array
}

const LOG_CENTROID_MIN_HZ = 80
const LOG_CENTROID_MAX_HZ = 6000
const LOG_CENTROID_SPAN = Math.log2(LOG_CENTROID_MAX_HZ / LOG_CENTROID_MIN_HZ)

function createFftWorkspace(size: number): FftWorkspace {
  const hann = new Float32Array(size)
  for (let i = 0; i < size; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (size - 1)))
  }

  const bits = Math.round(Math.log2(size))
  const bitRev = new Uint16Array(size)
  for (let i = 0; i < size; i++) {
    let x = i
    let rev = 0
    for (let b = 0; b < bits; b++) {
      rev = (rev << 1) | (x & 1)
      x >>= 1
    }
    bitRev[i] = rev
  }

  const half = size >> 1
  const cosTable = new Float32Array(half)
  const sinTable = new Float32Array(half)
  for (let i = 0; i < half; i++) {
    const angle = (-2 * Math.PI * i) / size
    cosTable[i] = Math.cos(angle)
    sinTable[i] = Math.sin(angle)
  }

  return {
    size,
    hann,
    bitRev,
    cosTable,
    sinTable,
    re: new Float32Array(size),
    im: new Float32Array(size),
  }
}

function fftInPlace(ws: FftWorkspace): void {
  const { size, bitRev, cosTable, sinTable, re, im } = ws

  for (let i = 0; i < size; i++) {
    const j = bitRev[i]
    if (j > i) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr
      const ti = im[i]; im[i] = im[j]; im[j] = ti
    }
  }

  for (let len = 2; len <= size; len <<= 1) {
    const halfLen = len >> 1
    const step = size / len
    for (let i = 0; i < size; i += len) {
      for (let j = 0; j < halfLen; j++) {
        const k = j * step
        const wr = cosTable[k]
        const wi = sinTable[k]
        const uIdx = i + j
        const vIdx = uIdx + halfLen
        const vr = re[vIdx] * wr - im[vIdx] * wi
        const vi = re[vIdx] * wi + im[vIdx] * wr
        re[vIdx] = re[uIdx] - vr
        im[vIdx] = im[uIdx] - vi
        re[uIdx] += vr
        im[uIdx] += vi
      }
    }
  }
}

function downsampleForSpectrum(samples: Float32Array, sampleRate: number): { samples: Float32Array; sampleRate: number } {
  if (sampleRate < 40000 || samples.length < 4) {
    return { samples, sampleRate }
  }
  const len = samples.length >> 1
  const out = new Float32Array(len)
  for (let i = 0; i < len; i++) {
    out[i] = (samples[i << 1] + samples[(i << 1) | 1]) * 0.5
  }
  return { samples: out, sampleRate: sampleRate / 2 }
}

/**
 * 自包含音频解码与分轨特征提取引擎（输出与 Beat Journey 完全兼容的 AnalysisResult）
 */
export class AudioFeatureExtractor {
  private readonly ffmpegBin: string

  constructor(ffmpegBin = process.env.FFMPEG_PATH?.trim() || 'ffmpeg') {
    this.ffmpegBin = ffmpegBin
  }

  /**
   * 用 FFmpeg 将原始音频文件解码为 44.1kHz 立体声 Planar Float32 PCM
   */
  async decodeToStereoPCM(filePath: string, sampleRate = 44100): Promise<StereoPCM> {
    const tmpOut = path.join(os.tmpdir(), `sp-pcm-${Date.now()}-${Math.random().toString(36).slice(2)}.f32le`)
    try {
      await new Promise<void>((resolve, reject) => {
        const DECODE_TIMEOUT_MS = 2 * 60_000
        const proc = spawn(
          this.ffmpegBin,
          ['-y', '-i', filePath, '-acodec', 'pcm_f32le', '-ar', String(sampleRate), '-ac', '2', '-f', 'f32le', tmpOut],
          { stdio: ['ignore', 'ignore', 'pipe'] },
        )
        let stderr = ''
        let timedOut = false
        const timer = setTimeout(() => {
          timedOut = true
          proc.kill('SIGKILL')
        }, DECODE_TIMEOUT_MS)

        proc.stderr?.on('data', (chunk: Buffer) => {
          if (stderr.length < 4096) stderr += chunk.toString('utf8')
        })
        proc.on('error', (err) => {
          clearTimeout(timer)
          reject(err)
        })
        proc.on('close', (code) => {
          clearTimeout(timer)
          if (timedOut) {
            reject(new Error(`ffmpeg decode timed out after ${DECODE_TIMEOUT_MS / 1000}s`))
          } else if (code === 0) {
            resolve()
          } else {
            reject(new Error(`ffmpeg exited with code ${code}: ${stderr.trim().slice(-300)}`))
          }
        })
      })

      const raw = await fs.promises.readFile(tmpOut)
      const interleaved = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4)
      const frameCount = interleaved.length >> 1
      const left = new Float32Array(frameCount)
      const right = new Float32Array(frameCount)
      for (let i = 0; i < frameCount; i++) {
        left[i] = interleaved[i << 1]
        right[i] = interleaved[(i << 1) | 1]
      }
      return { left, right, sampleRate }
    } finally {
      fs.rm(tmpOut, { force: true }, () => {})
    }
  }

  /**
   * 基于 HTDemucs 4 条干净分轨提取高精度节奏、旋律、音高与段落特征
   */
  analyzeWithStems(stems: MonoStems, mixMono: Float32Array): AnalysisResult {
    const sampleRate = stems.sampleRate
    const duration = mixMono.length / sampleRate

    // 1. 混音总能量（稍后结合人声/鼓组入场线索切分段落）
    const energyCurve = this.computeEnergyCurve(mixMono, sampleRate, 0.5)

    // 2. 鼓组轨：先按 p95 能量比判定是否存在真实鼓组，避免纯钢琴等无鼓曲把极弱分离串音放大为幽灵鼓点
    const mixSpectral = this.extractSpectralFeatures(mixMono, sampleRate)
    const drumSpectral = this.extractSpectralFeatures(stems.drums, sampleRate)
    const hasRealDrums = this.hasDrumPresence(drumSpectral.rms, mixSpectral.rms)
    const kickOnsets = hasRealDrums ? this.detectKickOnsets(stems.drums, sampleRate) : []
    const rawSnareOnsets = hasRealDrums
      ? this.pickAdaptivePeaks(
          drumSpectral.snareFlux,
          drumSpectral.sampleRate,
          drumSpectral.hopSize,
          {
            windowSize: 16,
            localMultiplier: 1.45,
            globalMultiplier: 0.30,
            minIntervalSec: 0.16,
          },
        )
      : []
    const snareOnsets = hasRealDrums
      ? this.filterSnareOnsetsAgainstKicks(rawSnareOnsets, kickOnsets, drumSpectral)
      : []

    // 3. 人声轨为主、伴奏轨补齐无人声区间的旋律起音与谱质心
    const vocalSpectral = this.extractSpectralFeatures(stems.vocals, sampleRate)
    const otherSpectral = this.extractSpectralFeatures(stems.other, sampleRate)
    const vocalOnsets = this.pickAdaptivePeaks(vocalSpectral.melodyFlux, vocalSpectral.sampleRate, vocalSpectral.hopSize, {
      windowSize: 16,
      localMultiplier: 1.6,
      globalMultiplier: 0.35,
      minIntervalSec: 0.12,
    })
    const otherOnsets = this.pickAdaptivePeaks(otherSpectral.melodyFlux, otherSpectral.sampleRate, otherSpectral.hopSize, {
      windowSize: 16,
      localMultiplier: 1.7,
      globalMultiplier: 0.4,
      minIntervalSec: 0.14,
    })
    const melodyOnsets = this.mergeVocalAndOtherOnsets(vocalOnsets, otherOnsets, vocalSpectral)
    const pitchCentroids = this.blendPitchCentroids(vocalSpectral, otherSpectral)
    const vocalNotes = extractVocalNotes(stems.vocals, sampleRate)

    // 结合人声首句开口与真实鼓组连续入场，避免轻快主歌被误吞进 24s 前奏上限
    const introCueSec = this.resolveIntroCueSec(vocalNotes, kickOnsets)
    const segments = this.detectSegments(energyCurve, introCueSec)

    // 4. 贝斯轨：干净低频能量曲线
    const lowEnergyCurve = this.computeEnergyCurve(stems.bass, sampleRate, 0.5)

    // 5. 全频 Onsets、小数 BPM 与最优相位拍点（无鼓曲回退混音轨，避免在极弱串音上算拍速）
    const onsets = this.detectOnsetsFromSpectral(mixSpectral)
    const bpmSource = hasRealDrums ? stems.drums : mixMono
    const bpm = this.detectBPM(bpmSource, sampleRate, onsets, kickOnsets)
    const beats = this.detectBeatsFromOnsets(mixMono, sampleRate, bpm, onsets, kickOnsets)

    return {
      version: '3.0',
      analysisEngine: 'demucs-onnx-v1',
      bpm,
      beats,
      onsets,
      energyCurve,
      segments,
      spectralFlux: [],
      duration,
      sampleRate,
      kickOnsets,
      snareOnsets,
      melodyOnsets,
      pitchCentroids,
      lowEnergyCurve,
      vocalNotes,
    }
  }

  /**
   * 推断前奏结束线索：
   * - 有人声曲优先取「连续稳定唱段入场」（4s 窗内至少 2 句有效人声且首句 >= 4.0s），过滤前奏单句哼唱或分离串音
   * - 纯器乐曲回退至「真实鼓组稳定连续入场」（>= 4.5s）
   */
  private resolveIntroCueSec(vocalNotes: readonly VocalNote[], kickOnsets: readonly number[]): number | undefined {
    const validVocals = vocalNotes.filter((vn) => vn.time >= 4.0 && vn.duration >= 0.35)
    if (validVocals.length >= 2) {
      for (let i = 0; i < validVocals.length - 1; i++) {
        if (validVocals[i + 1].time - validVocals[i].time <= 4.0) {
          return validVocals[i].time
        }
      }
    }

    // 无连续人声（纯器乐曲或极晚进唱）时再参考鼓组稳定连续入场
    if (vocalNotes.length < 6 && kickOnsets.length >= 3) {
      for (let i = 0; i <= kickOnsets.length - 3; i++) {
        if (kickOnsets[i] < 4.5) continue
        if (kickOnsets[i + 2] - kickOnsets[i] <= 2.5) {
          return kickOnsets[i]
        }
      }
    }

    return undefined
  }

  /**
   * 判定鼓轨相对混音是否存在真实鼓组（以 p95 帧 RMS 占比过滤纯钢琴/清唱的极微弱分离串音）
   */
  private hasDrumPresence(drumRms: Float32Array, mixRms: Float32Array): boolean {
    if (drumRms.length === 0 || mixRms.length === 0) return false
    const sortedDrum = Float32Array.from(drumRms).sort()
    const sortedMix = Float32Array.from(mixRms).sort()
    const drumP95 = quantileSorted(sortedDrum, 0.95)
    const mixP95 = quantileSorted(sortedMix, 0.95)
    return drumP95 > 1e-3 && mixP95 > 1e-4 && drumP95 / mixP95 >= 0.08
  }

  /**
   * 过滤与底鼓高度重合的锤头高频串扰：
   * 以非底鼓重合军鼓的中位谱通量为自校准基准，仅保留真实「底鼓 + 军鼓齐奏」的高爆发峰值
   */
  private filterSnareOnsetsAgainstKicks(
    rawSnareOnsets: number[],
    kickOnsets: number[],
    drumSpectral: SpectralFeatures,
  ): number[] {
    if (rawSnareOnsets.length === 0 || kickOnsets.length === 0) return rawSnareOnsets
    const { snareFlux, sampleRate, hopSize } = drumSpectral
    if (snareFlux.length === 0) return rawSnareOnsets

    const frameSec = hopSize / sampleRate
    // 低通底鼓检测存在约 15~35ms 群延迟，使用 45ms 窗口对齐底鼓与军鼓帧
    const syncWindowSec = 0.045
    const windowSize = 16
    const syncBoostRatio = 2.2

    const peakFluxAt = (t: number): { peakVal: number; burstVal: number; localMean: number } => {
      const center = Math.min(snareFlux.length - 1, Math.max(0, Math.round(t / frameSec)))
      const prev = snareFlux[Math.max(0, center - 1)]
      const cur = snareFlux[center]
      const next = snareFlux[Math.min(snareFlux.length - 1, center + 1)]
      const peakVal = Math.max(prev, cur, next)
      // 3 帧累计攻击通量，消除瞬态落点相对 FFT hop 的相位分裂误差
      const burstVal = prev + cur + next
      const start = Math.max(0, center - windowSize)
      const end = Math.min(snareFlux.length, center + windowSize)
      let localSum = 0
      for (let j = start; j < end; j++) localSum += snareFlux[j]
      const localMean = end > start ? localSum / (end - start) : 0
      return { peakVal, burstVal, localMean }
    }

    const candidates: Array<{
      time: number
      nearKick: boolean
      peakVal: number
      burstVal: number
      localMean: number
    }> = []
    const nonKickBursts: number[] = []
    let kickIdx = 0

    for (const t of rawSnareOnsets) {
      while (kickIdx < kickOnsets.length && kickOnsets[kickIdx] < t - syncWindowSec) {
        kickIdx++
      }
      const nearKick =
        kickIdx < kickOnsets.length && Math.abs(kickOnsets[kickIdx] - t) <= syncWindowSec
      const { peakVal, burstVal, localMean } = peakFluxAt(t)
      candidates.push({ time: t, nearKick, peakVal, burstVal, localMean })
      if (!nearKick) {
        nonKickBursts.push(burstVal)
      }
    }

    nonKickBursts.sort((a, b) => a - b)
    const refSnareBurst = nonKickBursts.length > 0 ? quantileSorted(nonKickBursts, 0.5) : 0

    const filtered: number[] = []
    for (const c of candidates) {
      if (!c.nearKick) {
        filtered.push(c.time)
        continue
      }
      if (c.peakVal >= c.localMean * syncBoostRatio && c.burstVal >= refSnareBurst * 0.65) {
        filtered.push(c.time)
      }
    }

    return filtered
  }

  /**
   * 合并人声起音与伴奏起音：人声有唱段优先跟人声，无人声间奏由 other 轨接管
   */
  private mergeVocalAndOtherOnsets(
    vocalOnsets: number[],
    otherOnsets: number[],
    vocalSpectral: SpectralFeatures,
  ): number[] {
    const vocalMax = maxValue(vocalSpectral.rms, 1e-6)
    const vocalFrameSec = vocalSpectral.hopSize / vocalSpectral.sampleRate
    const isVocalActiveAt = (t: number): boolean => {
      if (vocalSpectral.rms.length === 0) return false
      const idx = Math.min(vocalSpectral.rms.length - 1, Math.max(0, Math.round(t / vocalFrameSec)))
      return vocalSpectral.rms[idx] > vocalMax * 0.14
    }

    const merged = [...vocalOnsets]
    for (const t of otherOnsets) {
      if (!isVocalActiveAt(t)) {
        merged.push(t)
      }
    }
    merged.sort((a, b) => a - b)

    // 合并 100ms 内的重复起音
    const deduped: number[] = []
    for (const t of merged) {
      if (deduped.length === 0 || t - deduped[deduped.length - 1] >= 0.1) {
        deduped.push(t)
      }
    }
    return deduped
  }

  /**
   * 融合人声与伴奏谱质心：人声激活桶优先取 vocals，静音桶平滑回退到 other
   */
  private blendPitchCentroids(vocal: SpectralFeatures, other: SpectralFeatures): number[] {
    const len = Math.max(vocal.pitchCentroids.length, other.pitchCentroids.length)
    if (len === 0) return []
    const vocalMaxW = maxValue(vocal.centroidWeights, 1e-6)
    const out = new Array<number>(len)
    for (let i = 0; i < len; i++) {
      const vw = i < vocal.centroidWeights.length ? vocal.centroidWeights[i] : 0
      const vp = i < vocal.pitchCentroids.length ? vocal.pitchCentroids[i] : 0.5
      const op = i < other.pitchCentroids.length ? other.pitchCentroids[i] : 0.5
      out[i] = vw > vocalMaxW * 0.1 ? vp : op
    }
    return out
  }

  private extractSpectralFeatures(
    rawSamples: Float32Array,
    rawSampleRate: number,
    centroidHopSec = 0.25,
  ): SpectralFeatures {
    const { samples, sampleRate } = downsampleForSpectrum(rawSamples, rawSampleRate)
    const frameSize = 1024
    const hopSize = 512
    const numFrames = Math.floor((samples.length - frameSize) / hopSize)
    if (numFrames <= 0) {
      return {
        sampleRate,
        hopSize,
        rms: new Float32Array(0),
        fullFlux: new Float32Array(0),
        melodyFlux: new Float32Array(0),
        snareFlux: new Float32Array(0),
        pitchCentroids: [],
        centroidWeights: new Float64Array(0),
      }
    }

    const ws = createFftWorkspace(frameSize)
    const half = frameSize >> 1
    const invSize = 1 / frameSize
    const binHz = sampleRate / frameSize

    const melLowBin = Math.max(1, Math.floor((400 * frameSize) / sampleRate))
    const melHighBin = Math.min(half, Math.ceil((4000 * frameSize) / sampleRate))
    // 800Hz-4500Hz 聚焦军鼓中高频击打与响弦，同时削弱 >4500Hz 连续踩镲的基线抬升
    const snareLowBin = Math.max(1, Math.floor((800 * frameSize) / sampleRate))
    const snareHighBin = Math.min(half, Math.ceil((4500 * frameSize) / sampleRate))
    const cenLowBin = Math.max(1, Math.floor((LOG_CENTROID_MIN_HZ * frameSize) / sampleRate))
    const cenHighBin = Math.min(half, Math.ceil((LOG_CENTROID_MAX_HZ * frameSize) / sampleRate))

    const rms = new Float32Array(numFrames)
    const fullFlux = new Float32Array(numFrames)
    const melodyFlux = new Float32Array(numFrames)
    const snareFlux = new Float32Array(numFrames)
    const prevLogMag = new Float32Array(half + 1)

    const duration = samples.length / sampleRate
    const numBuckets = Math.max(1, Math.floor(duration / centroidHopSec))
    const bucketSum = new Float64Array(numBuckets)
    const bucketWeight = new Float64Array(numBuckets)

    for (let f = 0; f < numFrames; f++) {
      const offset = f * hopSize
      let energySum = 0
      for (let j = 0; j < frameSize; j++) {
        const s = samples[offset + j]
        energySum += s * s
        ws.re[j] = s * ws.hann[j]
        ws.im[j] = 0
      }
      rms[f] = Math.sqrt(energySum * invSize)

      fftInPlace(ws)

      let fFlux = 0
      let mFlux = 0
      let sFlux = 0
      let cenNum = 0
      let cenDen = 0

      for (let k = 1; k <= half; k++) {
        const mag = Math.sqrt(ws.re[k] * ws.re[k] + ws.im[k] * ws.im[k]) * invSize
        const logMag = Math.log1p(100 * mag)

        if (f > 0) {
          const diff = logMag - prevLogMag[k]
          if (diff > 0) {
            fFlux += diff
            if (k >= melLowBin && k <= melHighBin) mFlux += diff
            if (k >= snareLowBin && k <= snareHighBin) sFlux += diff
          }
        }
        prevLogMag[k] = logMag

        if (k >= cenLowBin && k <= cenHighBin) {
          cenNum += k * binHz * mag
          cenDen += mag
        }
      }

      fullFlux[f] = fFlux
      melodyFlux[f] = mFlux
      snareFlux[f] = sFlux

      if (cenDen > 1e-6) {
        const hz = cenNum / cenDen
        const clampedHz = Math.min(LOG_CENTROID_MAX_HZ, Math.max(LOG_CENTROID_MIN_HZ, hz))
        const normLogPitch = Math.log2(clampedHz / LOG_CENTROID_MIN_HZ) / LOG_CENTROID_SPAN
        const timeSec = (offset + (frameSize >> 1)) / sampleRate
        const bucket = Math.min(numBuckets - 1, Math.max(0, Math.floor(timeSec / centroidHopSec)))
        bucketSum[bucket] += normLogPitch * cenDen
        bucketWeight[bucket] += cenDen
      }
    }

    const pitchCentroids = new Array<number>(numBuckets)
    let lastValid = 0.5
    for (let i = 0; i < numBuckets; i++) {
      if (bucketWeight[i] > 0) {
        lastValid = Math.min(1, Math.max(0, bucketSum[i] / bucketWeight[i]))
      }
      pitchCentroids[i] = lastValid
    }

    return { sampleRate, hopSize, rms, fullFlux, melodyFlux, snareFlux, pitchCentroids, centroidWeights: bucketWeight }
  }

  private detectOnsetsFromSpectral(spectral: SpectralFeatures): number[] {
    const { rms, fullFlux, sampleRate, hopSize } = spectral
    const numFrames = rms.length
    if (numFrames <= 0) return []

    const maxRms = maxValue(rms, 1e-6)
    const maxFlux = maxValue(fullFlux, 1e-6)
    const combined = new Float32Array(numFrames)
    for (let i = 0; i < numFrames; i++) {
      const eDiff = i > 0 ? Math.max(0, rms[i] - rms[i - 1]) / maxRms : 0
      const fNorm = fullFlux[i] / maxFlux
      combined[i] = fNorm * 0.65 + eDiff * 0.35
    }

    return this.pickAdaptivePeaks(combined, sampleRate, hopSize, {
      windowSize: 16,
      localMultiplier: 1.75,
      globalMultiplier: 0.45,
      minIntervalSec: 0.1,
    })
  }

  private evaluatePhaseCoherence(
    events: ReadonlyArray<{ time: number; weight: number }>,
    beatInterval: number,
  ): { coherence: number; phase: number; hitRatio: number } {
    if (events.length === 0 || beatInterval <= 0) {
      return { coherence: 0, phase: 0, hitRatio: 0 }
    }

    const twoPiOverBeat = (2 * Math.PI) / beatInterval
    let sumCos = 0
    let sumSin = 0
    let totalWeight = 0

    for (let i = 0; i < events.length; i++) {
      const { time, weight } = events[i]
      const angle = time * twoPiOverBeat
      sumCos += weight * Math.cos(angle)
      sumSin += weight * Math.sin(angle)
      totalWeight += weight
    }

    if (totalWeight <= 0) return { coherence: 0, phase: 0, hitRatio: 0 }

    const coherence = Math.hypot(sumCos, sumSin) / totalWeight
    const rawAngle = Math.atan2(sumSin, sumCos)
    const phase = (((rawAngle / (2 * Math.PI)) % 1) + 1) % 1 * beatInterval

    let alignedWeight = 0
    for (let i = 0; i < events.length; i++) {
      const { time, weight } = events[i]
      const rel = (time - phase) / beatInterval
      if (Math.abs(rel - Math.round(rel)) < 0.12) alignedWeight += weight
    }

    return { coherence, phase, hitRatio: alignedWeight / totalWeight }
  }

  detectBPM(samples: Float32Array, sampleRate: number, onsets: number[], kickOnsets?: number[]): number {
    if (samples.length === 0) return 120

    const frameSize = Math.floor(sampleRate * 0.01)
    if (frameSize === 0) return 120
    const numFrames = Math.floor(samples.length / frameSize)
    if (numFrames < 2) return 120

    // 计算正向能量差分（Onset Strength Envelope），消除慢歌长音衰减引起的短 lag（倍频）虚高
    const diff = new Float32Array(numFrames)
    let prevRms = 0
    let diffSum = 0
    for (let i = 0; i < numFrames; i++) {
      let sum = 0
      const base = i * frameSize
      for (let j = 0; j < frameSize; j++) {
        const s = samples[base + j]
        sum += s * s
      }
      const rms = Math.sqrt(sum / frameSize)
      if (i > 0) {
        const d = Math.max(0, rms - prevRms)
        diff[i] = d
        diffSum += d
      }
      prevRms = rms
    }
    const meanDiff = diffSum / numFrames
    for (let i = 0; i < numFrames; i++) {
      diff[i] -= meanDiff
    }

    const fps = 100
    const minLag = Math.round((fps * 60) / 200)
    // 下探至 30 BPM，确保 60~119 BPM 慢歌的 0.5x 半小节谐波公平参与评分
    const maxLag = Math.round((fps * 60) / 30)
    const corr = new Float32Array(maxLag - minLag + 1)

    for (let lag = minLag; lag <= maxLag; lag++) {
      let sum = 0
      const count = numFrames - lag
      if (count <= 0) continue
      for (let i = 0; i < count; i++) {
        sum += diff[i] * diff[i + lag]
      }
      corr[lag - minLag] = sum / count
    }

    const peaks: { bpm: number; strength: number }[] = []
    for (let i = 1; i < corr.length - 1; i++) {
      if (corr[i] >= corr[i - 1] && corr[i] > corr[i + 1]) {
        peaks.push({ bpm: (60 * fps) / (i + minLag), strength: corr[i] })
      }
    }
    if (peaks.length === 0) return 120

    const peakNear = (target: number): number => {
      const sigma = target * 0.03
      let bestHit = 0
      for (const p of peaks) {
        const delta = Math.abs(p.bpm - target)
        if (delta <= target * 0.12) {
          const weighted = p.strength * Math.exp(-0.5 * (delta / sigma) ** 2)
          if (weighted > bestHit) bestHit = weighted
        }
      }
      return bestHit
    }

    let coarseBpm = 120
    let bestCoarseScore = -Infinity

    for (let bpm = 60; bpm <= 200; bpm++) {
      const family = peakNear(bpm) + 0.45 * peakNear(bpm * 0.5)
      const logDist = Math.log2(bpm / 115)
      const tempoPrior = 0.88 + 0.12 * Math.exp(-0.5 * (logDist / 0.55) ** 2)
      const score = family * tempoPrior
      if (score > bestCoarseScore) {
        bestCoarseScore = score
        coarseBpm = bpm
      }
    }

    const weightedEvents: Array<{ time: number; weight: number }> = []
    for (const t of onsets) weightedEvents.push({ time: t, weight: 1.0 })
    if (kickOnsets) {
      for (const t of kickOnsets) weightedEvents.push({ time: t, weight: 1.5 })
    }
    if (weightedEvents.length < 4) return coarseBpm

    const minFine = Math.max(60, coarseBpm - 3)
    const maxFine = Math.min(200, coarseBpm + 3)
    let bestFineBpm = coarseBpm
    let bestFineScore = -Infinity

    for (let step = 0; step <= Math.round((maxFine - minFine) * 10); step++) {
      const bpm = Math.round((minFine + step * 0.1) * 10) / 10
      const { coherence, hitRatio } = this.evaluatePhaseCoherence(weightedEvents, 60 / bpm)
      const distPenalty = Math.abs(bpm - coarseBpm) * 0.004
      const score = coherence * 0.6 + hitRatio * 0.4 - distPenalty
      if (score > bestFineScore) {
        bestFineScore = score
        bestFineBpm = bpm
      }
    }

    return bestFineBpm
  }

  private detectBeatsFromOnsets(
    samples: Float32Array,
    sampleRate: number,
    bpm: number,
    onsets: number[],
    kickOnsets?: number[],
  ): number[] {
    const beatInterval = 60 / bpm
    const duration = samples.length / sampleRate
    const beats: number[] = []

    const weightedEvents: Array<{ time: number; weight: number }> = []
    for (const t of onsets) weightedEvents.push({ time: t, weight: 1.0 })
    if (kickOnsets) {
      for (const t of kickOnsets) weightedEvents.push({ time: t, weight: 1.5 })
    }

    const phase = weightedEvents.length > 0
      ? this.evaluatePhaseCoherence(weightedEvents, beatInterval).phase
      : 0

    // 有鼓曲优先以真实底鼓作为微吸附锚点，窗口严格收紧至 ±25ms，避免 ±75ms 硬拉导致拍距畸变 140ms+
    const snapSource = kickOnsets && kickOnsets.length > 5 ? kickOnsets : onsets
    const snapWindowSec = 0.025

    let t = phase
    let snapIdx = 0
    while (t < duration) {
      while (snapIdx < snapSource.length && snapSource[snapIdx] < t - snapWindowSec) snapIdx++
      let bestSnap: number | null = null
      let bestDist = snapWindowSec
      for (let j = snapIdx; j < snapSource.length && snapSource[j] <= t + snapWindowSec; j++) {
        const dist = Math.abs(snapSource[j] - t)
        if (dist < bestDist) {
          bestDist = dist
          bestSnap = snapSource[j]
        }
      }
      beats.push(bestSnap ?? t)
      t += beatInterval
    }
    return beats
  }

  private pickAdaptivePeaks(
    signal: ArrayLike<number>,
    sampleRate: number,
    hopSize: number,
    options: { windowSize: number; localMultiplier: number; globalMultiplier: number; minIntervalSec: number },
  ): number[] {
    const len = signal.length
    if (len < 3) return []

    let total = 0
    for (let i = 0; i < len; i++) total += signal[i]
    const globalMean = total / len

    const { windowSize, localMultiplier, globalMultiplier, minIntervalSec } = options
    const peaks: Array<{ time: number; value: number }> = []
    // 单次敲击的瞬态起振窗（40ms）：同一次击打的微抖动双峰仅保留主峰，不随连续滚奏向后漂移
    const sameHitMergeSec = Math.min(minIntervalSec, 0.04)

    for (let i = 1; i < len - 1; i++) {
      let localSum = 0
      const start = Math.max(0, i - windowSize)
      const end = Math.min(len, i + windowSize)
      for (let j = start; j < end; j++) localSum += signal[j]
      const localMean = localSum / (end - start)

      const threshold = localMean * localMultiplier + globalMean * globalMultiplier
      if (signal[i] > threshold && signal[i] > signal[i - 1] && signal[i] >= signal[i + 1]) {
        const time = (i * hopSize) / sampleRate
        const last = peaks[peaks.length - 1]
        if (!last || time - last.time > minIntervalSec) {
          peaks.push({ time, value: signal[i] })
        } else if (time - last.time <= sameHitMergeSec && signal[i] > last.value) {
          peaks[peaks.length - 1] = { time, value: signal[i] }
        }
      }
    }

    return peaks.map((p) => p.time)
  }

  computeEnergyCurve(samples: Float32Array, sampleRate: number, windowSec = 0.5): number[] {
    const windowSize = Math.floor(sampleRate * windowSec)
    const numWindows = Math.floor(samples.length / windowSize)
    const curve: number[] = []

    for (let i = 0; i < numWindows; i++) {
      let sum = 0
      const base = i * windowSize
      for (let j = 0; j < windowSize; j++) {
        const s = samples[base + j]
        sum += s * s
      }
      curve.push(Math.sqrt(sum / windowSize))
    }
    return curve
  }

  detectSegments(energyCurve: number[], introCueSec?: number): Segment[] {
    const n = energyCurve.length
    if (n === 0) return []
    if (n <= 4) return [{ type: 'outro', startTime: 0, endTime: n * 0.5 }]

    const prefix = new Float64Array(n + 1)
    for (let i = 0; i < n; i++) prefix[i + 1] = prefix[i] + energyCurve[i]
    const radius = Math.min(5, Math.floor(n / 6))
    const smoothed = new Float64Array(n)
    for (let i = 0; i < n; i++) {
      const lo = Math.max(0, i - radius)
      const hi = Math.min(n - 1, i + radius)
      smoothed[i] = (prefix[hi + 1] - prefix[lo]) / (hi - lo + 1)
    }

    const bodyStart = Math.floor(n * 0.05)
    const bodyEnd = Math.max(bodyStart + 1, Math.floor(n * 0.95))
    const stride = Math.max(1, Math.floor((bodyEnd - bodyStart) / 2000))
    const sample: number[] = []
    for (let i = bodyStart; i < bodyEnd; i += stride) sample.push(smoothed[i])
    sample.sort((a, b) => a - b)

    const hasDynamics = quantileSorted(sample, 0.90) - quantileSorted(sample, 0.10) > 1e-4
    const chorusEnter = quantileSorted(sample, 0.60)
    const chorusExit = quantileSorted(sample, 0.46)

    const labels: SegmentType[] = new Array(n)
    let state: SegmentType = 'verse'
    for (let i = 0; i < n; i++) {
      if (hasDynamics) {
        if (state === 'verse' && smoothed[i] >= chorusEnter) state = 'chorus'
        else if (state === 'chorus' && smoothed[i] <= chorusExit) state = 'verse'
      }
      labels[i] = state
    }

    // 以中低能量线（p35）作为前奏/尾奏与主歌的切分边界，并结合人声/鼓组入场线索提前截断，避免轻快主歌被吞进 24s 前奏
    const introExit = quantileSorted(sample, 0.35)
    let introEnd = Math.min(16, Math.max(2, Math.floor(n * 0.05)))
    const maxIntro = Math.min(48, Math.floor(n * 0.14))
    while (introEnd < maxIntro && smoothed[introEnd] < introExit) introEnd++
    if (typeof introCueSec === 'number' && Number.isFinite(introCueSec) && introCueSec >= 4.0) {
      const cueIdx = Math.max(8, Math.floor(introCueSec / 0.5))
      if (cueIdx < introEnd) {
        introEnd = cueIdx
      }
    }
    let outroLen = Math.min(12, Math.max(2, Math.floor(n * 0.04)))
    const maxOutro = Math.min(36, Math.floor(n * 0.12))
    while (outroLen < maxOutro && n - 1 - outroLen > introEnd && smoothed[n - 1 - outroLen] < introExit) outroLen++
    labels.fill('intro', 0, Math.min(introEnd, n))
    labels.fill('outro', Math.max(introEnd, n - outroLen), n)

    const runs: Array<{ type: SegmentType; start: number; end: number }> = []
    for (let i = 0; i < n; i++) {
      const prev = runs[runs.length - 1]
      if (prev && prev.type === labels[i]) prev.end = i + 1
      else runs.push({ type: labels[i], start: i, end: i + 1 })
    }

    for (let i = 1; i < runs.length - 1; ) {
      if (runs[i].end - runs[i].start >= 16) { i++; continue }
      const canLeft = runs[i - 1].type !== 'intro'
      const canRight = runs[i + 1].type !== 'outro'
      if (!canLeft && !canRight) { i++; continue }
      const mergeLeft = canLeft && (!canRight || runs[i - 1].end - runs[i - 1].start >= runs[i + 1].end - runs[i + 1].start)
      if (mergeLeft) runs[i - 1].end = runs[i].end
      else runs[i + 1].start = runs[i].start
      runs.splice(i, 1)
      if (i > 0 && i < runs.length && runs[i - 1].type === runs[i].type) {
        runs[i - 1].end = runs[i].end
        runs.splice(i, 1)
      }
      i = Math.max(1, i - 1)
    }

    if (hasDynamics) {
      const rangeMean = (lo: number, hi: number): number => {
        if (hi <= lo) return 0
        let sum = 0
        for (let idx = lo; idx < hi; idx++) sum += smoothed[idx]
        return sum / (hi - lo)
      }

      for (let i = 0; i < runs.length - 1; i++) {
        const cur = runs[i]
        const next = runs[i + 1]
        if (cur.type !== 'verse' || next.type !== 'chorus') continue
        const len = cur.end - cur.start
        if (len < 24) continue
        const preLen = Math.min(24, Math.max(8, Math.floor(len * 0.35)))
        const split = cur.end - preLen
        if (split - cur.start < 16) continue

        const headMean = rangeMean(cur.start, split)
        const tailMean = rangeMean(split, cur.end)
        if (smoothed[cur.end - 1] > smoothed[split] * 1.08 && tailMean > headMean * 1.06) {
          const origEnd = cur.end
          cur.end = split
          runs.splice(i + 1, 0, { type: 'pre_chorus', start: split, end: origEnd })
          i++
        }
      }

      const firstChorusIdx = runs.findIndex((r) => r.type === 'chorus')
      const firstVerse = runs.find((r) => r.type === 'verse')
      const refVerseMean = firstVerse ? rangeMean(firstVerse.start, firstVerse.end) : chorusExit

      if (firstChorusIdx >= 0) {
        for (let i = firstChorusIdx + 1; i < runs.length - 1; i++) {
          const cur = runs[i]
          if (cur.type !== 'verse' || cur.end - cur.start < 16) continue
          if (rangeMean(cur.start, cur.end) < refVerseMean * 0.85) {
            cur.type = 'bridge'
          }
        }
      }
    }

    return runs.map((r) => ({ type: r.type, startTime: r.start * 0.5, endTime: r.end * 0.5 }))
  }

  detectKickOnsets(samples: Float32Array, sampleRate: number): number[] {
    const lowSamples = this.applyLowpass(samples, sampleRate, 220, 0.707)
    const frameSize = 1024
    const hopSize = 512
    const numFrames = Math.floor((lowSamples.length - frameSize) / hopSize)
    if (numFrames <= 0) return []

    const rms = new Float32Array(numFrames)
    for (let i = 0; i < numFrames; i++) {
      let sum = 0
      const offset = i * hopSize
      for (let j = 0; j < frameSize; j++) {
        const s = lowSamples[offset + j]
        sum += s * s
      }
      rms[i] = Math.sqrt(sum / frameSize)
    }

    const diff = new Float32Array(numFrames)
    for (let i = 1; i < numFrames; i++) {
      diff[i] = Math.max(0, rms[i] - rms[i - 1])
    }

    return this.pickAdaptivePeaks(diff, sampleRate, hopSize, {
      windowSize: 25,
      localMultiplier: 2.2,
      globalMultiplier: 0.8,
      minIntervalSec: 0.10,
    })
  }

  private applyLowpass(samples: Float32Array, sampleRate: number, freq: number, Q: number): Float32Array {
    const out = new Float32Array(samples.length)
    const w0 = (2 * Math.PI * freq) / sampleRate
    const cosw0 = Math.cos(w0)
    const alpha = Math.sin(w0) / (2 * Q)

    const b0 = (1 - cosw0) / 2
    const b1 = 1 - cosw0
    const b2 = (1 - cosw0) / 2
    const a0 = 1 + alpha
    const a1 = -2 * cosw0
    const a2 = 1 - alpha

    const nb0 = b0 / a0
    const nb1 = b1 / a0
    const nb2 = b2 / a0
    const na1 = a1 / a0
    const na2 = a2 / a0

    let x1 = 0, x2 = 0, y1 = 0, y2 = 0
    for (let i = 0; i < samples.length; i++) {
      const x0 = samples[i]
      const y0 = nb0 * x0 + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2
      out[i] = y0
      x2 = x1; x1 = x0
      y2 = y1; y1 = y0
    }
    return out
  }
}
