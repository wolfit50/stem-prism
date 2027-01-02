/**
 * 底层 DSP 频谱与滤波器纯函数模块（Radix-2 FFT、对数频谱通量、Biquad 低通滤波、自适应峰值拾取）
 * - 输入：单声道 Float32Array PCM 与采样率
 * - 输出：SpectralFeatures、起音/底鼓时间点与 RMS 能量曲线
 * - 依赖：无外部依赖（纯数值计算，与 beat-journey/server/src/services/audio/dsp-fft.ts 保持同构风格）
 */

export function quantileSorted(sorted: ArrayLike<number>, q: number): number {
  if (sorted.length === 0) return 0
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(q * (sorted.length - 1))))]
}

/**
 * 栈安全的最大值计算，避免对超长 TypedArray 使用 Math.max(...arr) 触发 RangeError
 */
export function maxValue(arr: ArrayLike<number>, floor = -Infinity): number {
  let max = floor
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > max) max = arr[i]
  }
  return max
}

export interface FftWorkspace {
  size: number
  hann: Float32Array
  bitRev: Uint16Array
  cosTable: Float32Array
  sinTable: Float32Array
  re: Float32Array
  im: Float32Array
}

export interface SpectralFeatures {
  sampleRate: number
  hopSize: number
  rms: Float32Array
  fullFlux: Float32Array
  melodyFlux: Float32Array
  snareFlux: Float32Array
  crashFlux: Float32Array
  pitchCentroids: number[]
  centroidWeights: Float64Array
}

const LOG_CENTROID_MIN_HZ = 80
const LOG_CENTROID_MAX_HZ = 6000
const LOG_CENTROID_SPAN = Math.log2(LOG_CENTROID_MAX_HZ / LOG_CENTROID_MIN_HZ)

export function createFftWorkspace(size: number): FftWorkspace {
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

/**
 * 原地 Radix-2 Cooley-Tukey FFT / 逆 FFT（纯 Float32Array 复用，零帧内堆分配；inverse=true 时按 1/N 归一化）
 */
export function fftInPlace(ws: FftWorkspace, inverse = false): void {
  const { size, bitRev, cosTable, sinTable, re, im } = ws

  for (let i = 0; i < size; i++) {
    const j = bitRev[i]
    if (j > i) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr
      const ti = im[i]; im[i] = im[j]; im[j] = ti
    }
  }

  const sign = inverse ? -1 : 1
  for (let len = 2; len <= size; len <<= 1) {
    const halfLen = len >> 1
    const step = size / len
    for (let i = 0; i < size; i += len) {
      for (let j = 0; j < halfLen; j++) {
        const k = j * step
        const wr = cosTable[k]
        const wi = sign * sinTable[k]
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

  if (inverse) {
    const invSize = 1 / size
    for (let i = 0; i < size; i++) {
      re[i] *= invSize
      im[i] *= invSize
    }
  }
}

export function ifftInPlace(ws: FftWorkspace): void {
  fftInPlace(ws, true)
}

/**
 * 若采样率 >= 40kHz，执行 2× 盒式降采样至 ~22050Hz（覆盖 0~11kHz），FFT 计算量减半
 */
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
 * 单次共享 Radix-2 FFT 频谱管线：同时计算 RMS、全频/旋律/军鼓对数通量与对数谱质心
 */
export function extractSpectralFeatures(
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
      crashFlux: new Float32Array(0),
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
  // 5000Hz-10000Hz 聚焦吊镲重击爆发频段（采样率 22050Hz 下上限 10kHz 位于 Nyquist 内）
  const crashLowBin = Math.max(1, Math.floor((5000 * frameSize) / sampleRate))
  const crashHighBin = Math.min(half, Math.ceil((10000 * frameSize) / sampleRate))
  const cenLowBin = Math.max(1, Math.floor((LOG_CENTROID_MIN_HZ * frameSize) / sampleRate))
  const cenHighBin = Math.min(half, Math.ceil((LOG_CENTROID_MAX_HZ * frameSize) / sampleRate))

  const rms = new Float32Array(numFrames)
  const fullFlux = new Float32Array(numFrames)
  const melodyFlux = new Float32Array(numFrames)
  const snareFlux = new Float32Array(numFrames)
  const crashFlux = new Float32Array(numFrames)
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
    let cFlux = 0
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
          if (k >= crashLowBin && k <= crashHighBin) cFlux += diff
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
    crashFlux[f] = cFlux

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

  return { sampleRate, hopSize, rms, fullFlux, melodyFlux, snareFlux, crashFlux, pitchCentroids, centroidWeights: bucketWeight }
}

/**
 * 滑动窗口自适应峰值拾取（复用于全频段 Onset、底鼓、军鼓与旋律起音检测）
 */
export function pickAdaptivePeaks(
  signal: ArrayLike<number>,
  sampleRate: number,
  hopSize: number,
  options: {
    windowSize: number
    localMultiplier: number
    globalMultiplier: number
    minIntervalSec: number
  },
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

export function detectOnsetsFromSpectral(spectral: SpectralFeatures): number[] {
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

  return pickAdaptivePeaks(combined, sampleRate, hopSize, {
    windowSize: 16,
    localMultiplier: 1.75,
    globalMultiplier: 0.45,
    minIntervalSec: 0.1,
  })
}

/**
 * 能量曲线（RMS）
 */
export function computeEnergyCurve(samples: Float32Array, sampleRate: number, windowSec = 0.5): number[] {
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

/**
 * 二阶数字双二阶低通滤波器
 */
export function applyLowpass(samples: Float32Array, sampleRate: number, freq: number, Q: number): Float32Array {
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

/**
 * 低频带起音检测通用管线（低通滤波 + 1024/512 帧 RMS 正向差分 + 自适应峰值拾取）
 */
function detectLowbandOnsets(
  samples: Float32Array,
  sampleRate: number,
  cutoffHz: number,
  peakOptions: {
    windowSize: number
    localMultiplier: number
    globalMultiplier: number
    minIntervalSec: number
  },
): number[] {
  if (samples.length < 1024 || sampleRate <= 0) return []
  const lowSamples = applyLowpass(samples, sampleRate, cutoffHz, 0.707)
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

  return pickAdaptivePeaks(diff, sampleRate, hopSize, peakOptions)
}

/**
 * 低频底鼓检测（135Hz 低通滤波 + RMS 正向差分 + 自适应峰值）
 * 收紧至 135Hz 以聚焦 50~120Hz 真实底鼓胸腔冲击，大幅降低 160~220Hz 肥厚军鼓基频串扰
 */
export function detectKickOnsets(samples: Float32Array, sampleRate: number): number[] {
  return detectLowbandOnsets(samples, sampleRate, 135, {
    windowSize: 25,
    localMultiplier: 2.2,
    globalMultiplier: 0.8,
    minIntervalSec: 0.10,
  })
}

/**
 * 吊镲重击爆发检测（5000~10000Hz 高频通量 + 严格局部/全局倍数门控 + >= 3.5s 冷却）
 * 自动过滤稳态 8 分/16 分踩镲，精准拾取进副歌/Drop/桥段的高潮吊镲锚点
 */
export function detectCrashOnsets(drumSpectral: SpectralFeatures): number[] {
  const { crashFlux, sampleRate, hopSize } = drumSpectral
  const len = crashFlux.length
  if (len < 16) return []

  let total = 0
  for (let i = 0; i < len; i++) total += crashFlux[i]
  const globalMean = total / len
  if (globalMean <= 1e-4) return []

  const sorted = Float32Array.from(crashFlux).sort()
  const p95 = quantileSorted(sorted, 0.95)
  const peakMax = sorted[sorted.length - 1]
  // 稳态踩镲与明亮开镲落在 p95 附近，真实高潮吊镲爆发显著高于 p95（>= 1.9x）且处于全曲强爆发梯队（>= 0.55x 峰值）
  const minPeakFloor = Math.max(globalMean * 5.0, p95 * 1.9, peakMax * 0.55)
  const minCrashSpacingSec = 3.5

  // 先以短间隔（0.25s）拾取全部显著高频瞬态，避免先到的弱踩镲按时间顺序误屏蔽 0.5s 后的强吊镲
  const rawPeaks = pickAdaptivePeaks(crashFlux, sampleRate, hopSize, {
    windowSize: 28,
    localMultiplier: 2.2,
    globalMultiplier: 1.2,
    minIntervalSec: 0.25,
  })

  const frameSec = hopSize / sampleRate
  const scored: Array<{ time: number; strength: number }> = []
  for (const t of rawPeaks) {
    const idx = Math.min(len - 1, Math.max(0, Math.round(t / frameSec)))
    const prev = crashFlux[Math.max(0, idx - 1)]
    const cur = crashFlux[idx]
    const next = crashFlux[Math.min(len - 1, idx + 1)]
    const strength = Math.max(prev, cur, next)
    if (strength >= minPeakFloor) {
      scored.push({ time: t, strength })
    }
  }

  // 按爆发强度降序执行 3.5s 非极大值抑制（NMS），确保真正的高潮吊镲稳赢邻近踩镲
  scored.sort((a, b) => b.strength - a.strength)
  const selected: number[] = []
  for (const item of scored) {
    if (selected.some((t) => Math.abs(t - item.time) < minCrashSpacingSec)) continue
    selected.push(item.time)
  }
  selected.sort((a, b) => a - b)
  return selected
}

/**
 * 贝斯分轨律动起音检测（380Hz 低通滤波 + RMS 正向差分 + 自适应峰值）
 * 聚焦 50~380Hz 贝斯拨弦、Slap 切分与 808 根音重击
 */
export function detectBassOnsets(bassSamples: Float32Array, sampleRate: number): number[] {
  return detectLowbandOnsets(bassSamples, sampleRate, 380, {
    windowSize: 20,
    localMultiplier: 1.85,
    globalMultiplier: 0.65,
    minIntervalSec: 0.16,
  })
}
