import type { VocalNote } from '../types.js'
import { maxValue, quantileSorted, type SpectralFeatures } from './dsp-fft.js'

/**
 * HTDemucs 分轨专属特征融合纯函数模块
 * - 用途：无鼓串音门控、军鼓/底鼓锤头串扰抑制、人声与伴奏旋律/谱质心融合、前奏入场线索推断
 * - 输入：各分轨的 SpectralFeatures、起音时间数组与人声音符序列
 * - 输出：清洗融合后的起音序列、谱质心曲线及前奏切分线索秒数
 * - 依赖：./dsp-fft.ts
 */

/**
 * 推断前奏结束线索：
 * - 若 0~4s 内即出现密集连续人声唱字（如开唱即炸场的 J-Pop / Rap），返回首句时刻（< 4s 时取消虚假纯前奏）
 * - 常规有人声曲取「连续稳定唱段入场」（4s 窗内至少 2 句 >=0.20s 人声，或 2.5s 窗内至少 4 个连续 vocalOnsets）
 * - 纯器乐曲回退至「真实鼓组稳定连续入场」（>= 4.5s）
 */
export function resolveIntroCueSec(
  vocalNotes: readonly VocalNote[],
  kickOnsets: readonly number[],
  vocalOnsets: readonly number[] = [],
): number | undefined {
  // 1. 检测开唱即入歌（或快嘴连续唱段）：2.5s 窗内连续 >= 4 个纯人声起音
  if (vocalOnsets.length >= 4) {
    for (let i = 0; i <= vocalOnsets.length - 4; i++) {
      if (vocalOnsets[i + 3] - vocalOnsets[i] <= 2.5) {
        return vocalOnsets[i]
      }
    }
  }

  // 2. 兼容无 vocalOnsets 场景：4s 窗内至少 2 句有效人声乐句（放宽至 >= 0.20s 以兼容快歌）
  const validVocals = vocalNotes.filter((vn) => vn.time >= 0.4 && vn.duration >= 0.20)
  if (validVocals.length >= 2) {
    for (let i = 0; i < validVocals.length - 1; i++) {
      if (validVocals[i + 1].time - validVocals[i].time <= 4.0) {
        return validVocals[i].time
      }
    }
  }

  // 3. 无连续人声（纯器乐曲或极晚进唱）时再参考鼓组稳定连续入场
  if (vocalNotes.length < 6 && vocalOnsets.length < 6 && kickOnsets.length >= 3) {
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
 * 判定人声轨相对混音是否存在真实人声（以 p95 帧 RMS 占比过滤纯钢琴/纯器乐的极微弱分离串音）
 */
export function hasVocalPresence(vocalRms: Float32Array, mixRms: Float32Array): boolean {
  if (vocalRms.length === 0 || mixRms.length === 0) return false
  const sortedVocal = Float32Array.from(vocalRms).sort()
  const sortedMix = Float32Array.from(mixRms).sort()
  const vocalP95 = quantileSorted(sortedVocal, 0.95)
  const mixP95 = quantileSorted(sortedMix, 0.95)
  return vocalP95 > 1e-3 && mixP95 > 1e-4 && vocalP95 / mixP95 >= 0.06
}

/**
 * 判定鼓轨相对混音是否存在真实鼓组（以 p95 帧 RMS 占比过滤纯钢琴/清唱的极微弱分离串音）
 */
export function hasDrumPresence(drumRms: Float32Array, mixRms: Float32Array): boolean {
  if (drumRms.length === 0 || mixRms.length === 0) return false
  const sortedDrum = Float32Array.from(drumRms).sort()
  const sortedMix = Float32Array.from(mixRms).sort()
  const drumP95 = quantileSorted(sortedDrum, 0.95)
  const mixP95 = quantileSorted(sortedMix, 0.95)
  return drumP95 > 1e-3 && mixP95 > 1e-4 && drumP95 / mixP95 >= 0.08
}

/**
 * 判定贝斯轨相对混音是否存在真实贝斯（以 0.5s 能量曲线 P95 占比过滤纯钢琴/清唱微弱串音）
 */
export function hasBassPresence(bassCurve: readonly number[], mixCurve: readonly number[]): boolean {
  if (bassCurve.length === 0 || mixCurve.length === 0) return false
  const sortedBass = [...bassCurve].sort((a, b) => a - b)
  const sortedMix = [...mixCurve].sort((a, b) => a - b)
  const bassP95 = quantileSorted(sortedBass, 0.95)
  const mixP95 = quantileSorted(sortedMix, 0.95)
  return bassP95 > 1e-3 && mixP95 > 1e-4 && bassP95 / mixP95 >= 0.06
}

/**
 * 过滤与底鼓高度重合的锤头高频串扰：
 * 以非底鼓重合军鼓的中位谱通量为自校准基准，仅保留真实「底鼓 + 军鼓齐奏」的高爆发峰值
 */
export function filterSnareOnsetsAgainstKicks(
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
  const nonKickRef = nonKickBursts.length > 0 ? quantileSorted(nonKickBursts, 0.5) : 0
  // 四拍舞曲（每拍都有底鼓）中非重合军鼓很少，若占比 <35% 则改用全体候选 P68 自校准，避免基准塌缩误放纯底鼓锤头声
  const allBursts = candidates.map((c) => c.burstVal).sort((a, b) => a - b)
  const refSnareBurst =
    nonKickBursts.length >= 6 && nonKickBursts.length >= candidates.length * 0.35
      ? nonKickRef
      : Math.max(nonKickRef, quantileSorted(allBursts, 0.68))

  const filtered: number[] = []
  for (const c of candidates) {
    if (!c.nearKick) {
      filtered.push(c.time)
      continue
    }
    if (c.peakVal >= c.localMean * syncBoostRatio && c.burstVal >= refSnareBurst * 0.68) {
      filtered.push(c.time)
    }
  }

  return filtered
}

/**
 * 合并人声起音与伴奏起音：人声有唱段优先跟人声，无人声间奏由 other 轨接管
 */
export function mergeVocalAndOtherOnsets(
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
export function blendPitchCentroids(vocal: SpectralFeatures, other: SpectralFeatures): number[] {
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
