import type { Segment, SegmentType } from '../types.js'
import { detectOnsetsFromSpectral, extractSpectralFeatures, quantileSorted } from './dsp-fft.js'

/**
 * 底层节奏与结构分析纯函数模块（相位一致性、小数 BPM 检测、拍点对齐与段落切分）
 * - 输入：单声道 Float32Array PCM、起音/底鼓/军鼓时间点、能量曲线
 * - 输出：小数 BPM、对齐后的拍点序列与乐曲结构段落
 * - 依赖：./dsp-fft.ts（核心算法逻辑与 beat-journey/server/src/services/audio/dsp-rhythm.ts 对齐，调用输入按分轨/混音定位各自维护）
 */

/**
 * 计算事件序列在候选拍长下的加权相位一致性（Rayleigh 向量长度）与最优相位
 */
export function evaluatePhaseCoherence(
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
    const frac = Math.abs(rel - Math.round(rel))
    if (frac < 0.12) alignedWeight += weight
  }

  return { coherence, phase, hitRatio: alignedWeight / totalWeight }
}

/** 单遍 25s 分桶相位一致性：同步产出全曲与分窗一致性，抗中段停顿与漂移 */
function evaluateBucketCoherence(
  events: ReadonlyArray<{ time: number; weight: number }>,
  beatInterval: number,
  durationSec: number,
): { effCoh: number; winCoh: number; hitRatio: number } {
  const buckets = durationSec <= 30 ? 1 : Math.max(1, Math.ceil(durationSec / 25))
  if (buckets === 1) {
    const res = evaluatePhaseCoherence(events, beatInterval)
    return { effCoh: res.coherence, winCoh: res.coherence, hitRatio: res.hitRatio }
  }
  const cos = new Float64Array(buckets)
  const sin = new Float64Array(buckets)
  const wSum = new Float64Array(buckets)
  const twoPiOverBeat = (2 * Math.PI) / beatInterval
  let gCos = 0, gSin = 0, totalW = 0
  for (let i = 0; i < events.length; i++) {
    const { time, weight } = events[i]
    const b = Math.min(buckets - 1, Math.max(0, Math.floor(time / 25)))
    const angle = time * twoPiOverBeat
    const c = weight * Math.cos(angle), s = weight * Math.sin(angle)
    cos[b] += c; sin[b] += s; wSum[b] += weight
    gCos += c; gSin += s; totalW += weight
  }
  if (totalW <= 0) return { effCoh: 0, winCoh: 0, hitRatio: 0 }
  const phases = new Float64Array(buckets)
  let winMag = 0
  for (let b = 0; b < buckets; b++) {
    if (wSum[b] <= 0) continue
    winMag += Math.hypot(cos[b], sin[b])
    phases[b] = (((Math.atan2(sin[b], cos[b]) / (2 * Math.PI)) % 1) + 1) % 1 * beatInterval
  }
  let hitW = 0
  for (let i = 0; i < events.length; i++) {
    const { time, weight } = events[i]
    const b = Math.min(buckets - 1, Math.max(0, Math.floor(time / 25)))
    const rel = (time - phases[b]) / beatInterval
    if (Math.abs(rel - Math.round(rel)) < 0.12) hitW += weight
  }
  const winCoh = winMag / totalW
  return { effCoh: Math.max(Math.hypot(gCos, gSin) / totalW, winCoh), winCoh, hitRatio: hitW / totalW }
}

/**
 * BPM 检测：能量包自相关倍频族粗搜 + 120 BPM 拍感先验 + ±3 BPM 小数细搜 + 1x/2x 反拍抵消消歧
 */
export function detectBPM(
  samples: Float32Array,
  sampleRate: number,
  onsets?: number[],
  kickOnsets?: number[],
  snareOnsets?: number[],
): number {
  if (samples.length === 0) return 120

  const frameSize = Math.floor(sampleRate * 0.01) // 10ms
  if (frameSize === 0) return 120
  const numFrames = Math.floor(samples.length / frameSize)
  if (numFrames < 2) return 120

  // 正向能量差分（Onset Strength Envelope），消除慢歌长音衰减引起的倍频虚高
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

  // 自相关，lag 下探至 30 BPM 确保 60~119 BPM 慢歌的 0.5x 半小节谐波公平参与评分
  const fps = 100
  const minLag = Math.round((fps * 60) / 200) // 200 BPM
  const maxLag = Math.round((fps * 60) / 30)  // 30 BPM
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

  const onsetList = onsets ?? detectOnsetsFromSpectral(extractSpectralFeatures(samples, sampleRate))
  const weightedEvents: Array<{ time: number; weight: number }> = []
  for (const t of onsetList) weightedEvents.push({ time: t, weight: 1.0 })
  if (kickOnsets) {
    for (const t of kickOnsets) weightedEvents.push({ time: t, weight: 1.5 })
  }
  if (snareOnsets) {
    for (const t of snareOnsets) weightedEvents.push({ time: t, weight: 1.5 })
  }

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

  // 1. 粗搜整数 BPM（60~200）：主峰 1x + 半小节谐波 0.5x 加权
  let coarseBpm = 120
  let bestCoarseScore = -Infinity

  for (let bpm = 60; bpm <= 200; bpm++) {
    const family = peakNear(bpm) + 0.45 * peakNear(bpm * 0.5)
    const logDist = Math.log2(bpm / 120)
    const tempoPrior = 0.72 + 0.28 * Math.exp(-0.5 * (logDist / 0.55) ** 2)

    const score = family * tempoPrior
    if (score > bestCoarseScore) {
      bestCoarseScore = score
      coarseBpm = bpm
    }
  }

  if (weightedEvents.length < 4) return coarseBpm

  const durationSec = samples.length / sampleRate
  const kickCount = kickOnsets?.length ?? 0
  const snareCount = snareOnsets?.length ?? 0
  const totalDrums = kickCount + snareCount
  // 仅在分轨双鼓均存在时评估每拍鼓点密度，避免无军鼓混音模式低估
  const drumHpb = (bpm: number): number | null =>
    kickCount >= 8 && snareCount >= 8 && totalDrums >= 24 && durationSec > 0
      ? totalDrums / ((durationSec * bpm) / 60)
      : null

  // 2. ±3 BPM 0.1 步长细搜小数 BPM（兼顾全曲锐度与分桶抗漂移）
  const runFineSearch = (centerBpm: number) => {
    const minFine = Math.max(60, centerBpm - 3)
    const maxFine = Math.min(200, centerBpm + 3)
    let bestBpm = centerBpm, bestScore = -Infinity, bestWinCoh = 0
    for (let step = 0; step <= Math.round((maxFine - minFine) * 10); step++) {
      const bpm = Math.round((minFine + step * 0.1) * 10) / 10
      const { effCoh, winCoh, hitRatio } = evaluateBucketCoherence(weightedEvents, 60 / bpm, durationSec)
      const score = effCoh * 0.6 + hitRatio * 0.4 - Math.abs(bpm - centerBpm) * 0.004
      if (score > bestScore) {
        bestScore = score; bestBpm = bpm; bestWinCoh = winCoh
      }
    }
    return { bpm: bestBpm, winCoh: bestWinCoh }
  }

  let bestFine = runFineSearch(coarseBpm)

  // 3a. 1x → 2x（反拍抵消 / 每拍鼓点过密 >=3.2 救回折半快歌）
  if (coarseBpm <= 100 && coarseBpm * 2 <= 200) {
    const p1 = peakNear(coarseBpm), p2 = peakNear(coarseBpm * 2)
    const ratio = p1 > 0 ? p2 / p1 : 0
    const d1 = drumHpb(bestFine.bpm)
    if (ratio >= 0.30 || (d1 !== null && d1 >= 3.2 && ratio >= 0.15)) {
      const dbl = runFineSearch(coarseBpm * 2)
      const w1 = bestFine.winCoh, w2 = dbl.winCoh
      const shouldDouble =
        (w1 < 0.22 && w2 >= 0.20 && w2 >= w1 * 1.8) ||
        (d1 !== null && d1 >= 3.2 && w2 >= w1 * 0.9) ||
        (coarseBpm <= 78 && ratio >= 0.45 && w2 >= 0.25 && w2 >= w1 + 0.12 && (d1 === null || d1 >= 1.8))
      if (shouldDouble) bestFine = dbl
    }
  }

  // 3b. 2x → 0.5x（整曲每拍鼓点 <0.9 拦住抒情慢歌翻倍）
  const dCur = bestFine.bpm >= 120 ? drumHpb(bestFine.bpm) : null
  if (dCur !== null && dCur < 0.90 && peakNear(bestFine.bpm * 0.5) >= peakNear(bestFine.bpm) * 0.45) {
    const half = runFineSearch(bestFine.bpm * 0.5)
    if (half.winCoh >= 0.18) bestFine = half
  }

  return bestFine.bpm
}

/**
 * 基于最优相位锚点生成节拍序列（避免前奏杂音或弱起音导致全曲错拍）
 */
export function detectBeatsFromOnsets(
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
    ? evaluatePhaseCoherence(weightedEvents, beatInterval).phase
    : 0

  // 有鼓曲优先以真实底鼓作为微吸附锚点，窗口严格收紧至 ±25ms，避免 ±75ms 硬拉导致拍距畸变
  const snapSource = kickOnsets && kickOnsets.length > 5 ? kickOnsets : onsets
  const snapWindowSec = 0.025

  let t = phase
  let snapIdx = 0

  while (t < duration) {
    while (snapIdx < snapSource.length && snapSource[snapIdx] < t - snapWindowSec) {
      snapIdx++
    }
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

/**
 * 段落检测（5.5s 滑动均值平滑 + 曲内分位数滞回 + 合并 <8s 碎片段 + pre_chorus/bridge 识别，每帧 0.5s）
 */
export function detectSegments(energyCurve: number[], introCueSec?: number): Segment[] {
  const n = energyCurve.length
  if (n === 0) return []
  if (n <= 4) return [{ type: 'outro', startTime: 0, endTime: n * 0.5 }]

  // 前缀和滑动均值平滑
  const prefix = new Float64Array(n + 1)
  for (let i = 0; i < n; i++) prefix[i + 1] = prefix[i] + energyCurve[i]
  const radius = Math.min(5, Math.floor(n / 6))
  const smoothed = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - radius)
    const hi = Math.min(n - 1, i + radius)
    smoothed[i] = (prefix[hi + 1] - prefix[lo]) / (hi - lo + 1)
  }

  // 采样主体区间计算分位数滞回阈值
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

  // 划分首尾 intro / outro（以 p35 主歌起势线切分，并结合人声/鼓组入场线索提前截断）
  const introExit = quantileSorted(sample, 0.35)
  let introEnd = Math.min(16, Math.max(2, Math.floor(n * 0.05)))
  const maxIntro = Math.min(48, Math.floor(n * 0.14))
  while (introEnd < maxIntro && smoothed[introEnd] < introExit) introEnd++
  if (typeof introCueSec === 'number' && Number.isFinite(introCueSec) && introCueSec >= 0) {
    // 0~4s 内即开唱直入（如《偶像》0.56s 开唱）时直接取消虚假前奏段，交由真实能量曲线判定 verse/chorus
    const cueIdx = introCueSec < 4.0 ? 0 : Math.floor(introCueSec / 0.5)
    if (cueIdx < introEnd) {
      introEnd = cueIdx
    }
  }
  let outroLen = Math.min(12, Math.max(2, Math.floor(n * 0.04)))
  const maxOutro = Math.min(36, Math.floor(n * 0.12))
  while (outroLen < maxOutro && n - 1 - outroLen > introEnd && smoothed[n - 1 - outroLen] < introExit) outroLen++
  labels.fill('intro', 0, Math.min(introEnd, n))
  labels.fill('outro', Math.max(introEnd, n - outroLen), n)

  // 聚合相邻同类型区间并吸收 <8s（16 帧）主体碎片段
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

    // 1. 识别 pre_chorus：紧贴 chorus 之前的 verse，若末尾 4~12s 明显爬升则切分出 pre_chorus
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

    // 2. 识别 bridge：位于首次 chorus 之后、能量明显低于首段 verse 的低谷段落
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
