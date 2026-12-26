import type { VocalNote } from '../types.js'

/**
 * 轻量纯 JS YIN F0 人声基频与延音提取模块
 *
 * 用途：基于 HTDemucs 分离出的干净 vocals 单声道轨提取高置信度人声乐句（起音、持续时长、归一化对数音高），
 *       供 Beat Journey 4K 与 3D 跑酷谱面生成器生成精准的人声长条与旋律走向。
 * 输入：vocals 单声道 PCM（Float32Array）与采样率（Hz）
 * 输出：按时间升序排列的 VocalNote[]（仅保留持续 >= 0.105s 的稳定发声乐句，覆盖 160+ BPM 快嘴 8 分唱字与延音）
 * 依赖：仅依赖 ../types.js，无外部第三方包依赖，可独立单元测试
 */

const TARGET_SAMPLE_RATE = 11025
const FRAME_SIZE = 512
const HALF_WINDOW = FRAME_SIZE >> 1 // 256 采样，覆盖最低 ~43Hz
const HOP_SIZE = 256 // ~23.2ms @ 11025Hz

const VOCAL_MIN_HZ = 85
const VOCAL_MAX_HZ = 1000
const VOCAL_LOG_SPAN = Math.log2(VOCAL_MAX_HZ / VOCAL_MIN_HZ)

/** YIN 绝对置信度阈值（越小越严格，0.21 兼顾干净人声准度与快嘴合唱/气声说唱韧性） */
const YIN_THRESHOLD = 0.21
/** 最小有效人声唱字持续时长（秒，0.105s 可捕捉 160+ BPM 快嘴 8 分唱字，同时仍过滤 <=0.08s 爆破/气声碎片） */
const MIN_NOTE_DURATION_SEC = 0.105
/** 同一延音段内允许的最大相邻帧音高波动（约 2.2 个半音，兼容人声自然颤音） */
const MAX_PITCH_DRIFT_NORM = 2.2 / (12 * VOCAL_LOG_SPAN)
/** 同一延音段内允许桥接的最大短暂静音/清辅音帧数（3 帧 ≈ 70ms） */
const MAX_BRIDGE_UNVOICED_FRAMES = 3

/**
 * 整数倍均值降采样至接近 11025Hz，兼顾抗混叠与纯 JS 运行速度
 */
function downsampleVocal(
  samples: Float32Array,
  sampleRate: number,
): { samples: Float32Array; sampleRate: number } {
  const factor = Math.max(1, Math.round(sampleRate / TARGET_SAMPLE_RATE))
  if (factor <= 1) return { samples, sampleRate }
  const outLen = Math.floor(samples.length / factor)
  const out = new Float32Array(outLen)
  const inv = 1 / factor
  for (let i = 0; i < outLen; i++) {
    let sum = 0
    const base = i * factor
    for (let k = 0; k < factor; k++) sum += samples[base + k]
    out[i] = sum * inv
  }
  return { samples: out, sampleRate: sampleRate / factor }
}

/**
 * 将基频（Hz）映射至 [0, 1] 对数音高区间（85Hz -> 0, 1000Hz -> 1）
 */
export function hzToNormalizedVocalPitch(hz: number): number {
  const clamped = Math.min(VOCAL_MAX_HZ, Math.max(VOCAL_MIN_HZ, hz))
  return Math.log2(clamped / VOCAL_MIN_HZ) / VOCAL_LOG_SPAN
}

/**
 * 对单帧音频执行 YIN CMNDF（累积均值归一化差分函数）基频估计
 * 返回估计基频（Hz），若置信度不足或超出人声频段则返回 0
 */
function estimateFramePitchHz(
  samples: Float32Array,
  offset: number,
  sampleRate: number,
  minLag: number,
  maxLag: number,
  diffBuf: Float32Array,
  cmndfBuf: Float32Array,
): number {
  diffBuf[0] = 0
  cmndfBuf[0] = 1
  let runningSum = 0

  for (let tau = 1; tau <= maxLag; tau++) {
    let sum = 0
    for (let j = 0; j < HALF_WINDOW; j++) {
      const delta = samples[offset + j] - samples[offset + j + tau]
      sum += delta * delta
    }
    diffBuf[tau] = sum
    runningSum += sum
    cmndfBuf[tau] = runningSum > 1e-12 ? (sum * tau) / runningSum : 1
  }

  // 在 [minLag, maxLag] 内寻找首个跌破阈值后的局部极小值
  let bestTau = -1
  for (let tau = minLag; tau <= maxLag; tau++) {
    if (cmndfBuf[tau] < YIN_THRESHOLD) {
      while (tau + 1 <= maxLag && cmndfBuf[tau + 1] < cmndfBuf[tau]) {
        tau++
      }
      bestTau = tau
      break
    }
  }

  if (bestTau < minLag) return 0

  // 抛物线插值获得亚采样精度延迟
  let refinedTau = bestTau
  if (bestTau > minLag && bestTau < maxLag) {
    const y0 = cmndfBuf[bestTau - 1]
    const y1 = cmndfBuf[bestTau]
    const y2 = cmndfBuf[bestTau + 1]
    const denom = 2 * (y0 - 2 * y1 + y2)
    if (Math.abs(denom) > 1e-9) {
      const shift = (y0 - y2) / denom
      if (Math.abs(shift) <= 1) {
        refinedTau = bestTau + shift
      }
    }
  }

  const hz = sampleRate / refinedTau
  if (!Number.isFinite(hz) || hz < VOCAL_MIN_HZ || hz > VOCAL_MAX_HZ) return 0
  return hz
}

/**
 * 5 点中值滤波（仅在有效有声帧邻域内平滑），抑制偶发八度跳变与单帧异常尖刺
 */
function medianFilterPitchFrames(rawPitch: Float32Array): Float32Array {
  const len = rawPitch.length
  const out = new Float32Array(len)
  const buf: number[] = []

  for (let i = 0; i < len; i++) {
    if (rawPitch[i] < 0) {
      out[i] = -1
      continue
    }
    buf.length = 0
    const lo = Math.max(0, i - 2)
    const hi = Math.min(len - 1, i + 2)
    for (let j = lo; j <= hi; j++) {
      if (rawPitch[j] >= 0) buf.push(rawPitch[j])
    }
    if (buf.length < 2) {
      // 孤立单帧极可能是瞬态噪声，直接过滤
      out[i] = -1
      continue
    }
    buf.sort((a, b) => a - b)
    out[i] = buf[buf.length >> 1]
  }
  return out
}

/**
 * 从分离后的干净 vocals 音轨提取稳定人声延音音符列表
 */
export function extractVocalNotes(vocals: Float32Array, rawSampleRate: number): VocalNote[] {
  if (vocals.length === 0 || rawSampleRate <= 0) return []

  const { samples, sampleRate } = downsampleVocal(vocals, rawSampleRate)
  const numFrames = Math.floor((samples.length - FRAME_SIZE) / HOP_SIZE)
  if (numFrames <= 0) return []

  // 1. 预计算每帧 RMS 与自适应静音门限（基于曲内 P95 响度，兼容不同母带电平）
  const frameRms = new Float32Array(numFrames)
  const rmsForQuantile: number[] = []
  for (let f = 0; f < numFrames; f++) {
    const offset = f * HOP_SIZE
    let sumSq = 0
    for (let j = 0; j < FRAME_SIZE; j++) {
      const s = samples[offset + j]
      sumSq += s * s
    }
    const rms = Math.sqrt(sumSq / FRAME_SIZE)
    frameRms[f] = rms
    if (rms > 1e-5) rmsForQuantile.push(rms)
  }

  if (rmsForQuantile.length === 0) return []
  rmsForQuantile.sort((a, b) => a - b)
  const rmsP95 = rmsForQuantile[Math.min(rmsForQuantile.length - 1, Math.floor(rmsForQuantile.length * 0.95))]
  const rmsGate = Math.max(0.0035, rmsP95 * 0.09)

  // 2. 逐帧执行 YIN 基频估计（-1 表示无声或非周期性清辅音帧）
  const minLag = Math.max(2, Math.floor(sampleRate / VOCAL_MAX_HZ))
  const maxLag = Math.min(HALF_WINDOW - 1, Math.ceil(sampleRate / VOCAL_MIN_HZ))
  if (maxLag <= minLag) return []

  const diffBuf = new Float32Array(maxLag + 1)
  const cmndfBuf = new Float32Array(maxLag + 1)
  const rawPitch = new Float32Array(numFrames)
  rawPitch.fill(-1)

  for (let f = 0; f < numFrames; f++) {
    if (frameRms[f] < rmsGate) continue
    const hz = estimateFramePitchHz(
      samples,
      f * HOP_SIZE,
      sampleRate,
      minLag,
      maxLag,
      diffBuf,
      cmndfBuf,
    )
    if (hz > 0) {
      rawPitch[f] = hzToNormalizedVocalPitch(hz)
    }
  }

  // 3. 中值滤波去除八度跳变与单帧噪点
  const smoothPitch = medianFilterPitchFrames(rawPitch)

  // 4. 聚合连续稳定音高段，过滤短于 MIN_NOTE_DURATION_SEC 的碎片
  const hopSec = HOP_SIZE / sampleRate
  const notes: VocalNote[] = []

  let segStartFrame = -1
  let segLastVoicedFrame = -1
  let segPitches: number[] = []
  let segRefPitch = 0
  let unvoicedGap = 0

  const flushSegment = (): void => {
    if (segStartFrame < 0 || segLastVoicedFrame < segStartFrame || segPitches.length === 0) {
      segStartFrame = -1
      segLastVoicedFrame = -1
      segPitches = []
      unvoicedGap = 0
      return
    }
    const startSec = segStartFrame * hopSec
    const endSec = (segLastVoicedFrame + 1) * hopSec
    const durationSec = endSec - startSec
    if (durationSec >= MIN_NOTE_DURATION_SEC) {
      segPitches.sort((a, b) => a - b)
      const medianPitch = segPitches[segPitches.length >> 1]
      notes.push({
        time: Math.round(startSec * 1000) / 1000,
        duration: Math.round(durationSec * 1000) / 1000,
        pitch: Math.round(medianPitch * 1000) / 1000,
      })
    }
    segStartFrame = -1
    segLastVoicedFrame = -1
    segPitches = []
    unvoicedGap = 0
  }

  for (let f = 0; f < numFrames; f++) {
    const p = smoothPitch[f]
    if (p < 0) {
      if (segStartFrame >= 0) {
        unvoicedGap++
        if (unvoicedGap > MAX_BRIDGE_UNVOICED_FRAMES) {
          flushSegment()
        }
      }
      continue
    }

    if (segStartFrame < 0) {
      segStartFrame = f
      segLastVoicedFrame = f
      segPitches = [p]
      segRefPitch = p
      unvoicedGap = 0
      continue
    }

    if (Math.abs(p - segRefPitch) <= MAX_PITCH_DRIFT_NORM) {
      segLastVoicedFrame = f
      segPitches.push(p)
      // 指数移动平滑参考音高，平滑吸收缓慢滑音同时保持跳音分段敏感度
      segRefPitch = segRefPitch * 0.8 + p * 0.2
      unvoicedGap = 0
    } else {
      flushSegment()
      segStartFrame = f
      segLastVoicedFrame = f
      segPitches = [p]
      segRefPitch = p
      unvoicedGap = 0
    }
  }
  flushSegment()

  return notes
}
