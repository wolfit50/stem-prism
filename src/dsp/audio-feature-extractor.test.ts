import { describe, it, expect } from 'vitest'
import { AudioFeatureExtractor } from './audio-feature-extractor.js'
import type { MonoStems } from '../types.js'

/**
 * 合成受控的鼓组测试音频：
 * - 底鼓：80Hz 低频衰减脉冲 + 轻微 1.8kHz 锤头瞬态
 * - 军鼓：1.0kHz / 1.8kHz / 3.1kHz 中高频叠加衰减爆发
 * - 连续踩镲：6.5kHz 16 分音符轻敲（验证不会引发军鼓误报）
 */
function buildSyntheticDrums(options: {
  sampleRate: number
  durationSec: number
  kickTimes: number[]
  snareTimes: number[]
  hihatIntervalSec?: number
}): Float32Array {
  const { sampleRate, durationSec, kickTimes, snareTimes, hihatIntervalSec } = options
  const totalSamples = Math.floor(sampleRate * durationSec)
  const drums = new Float32Array(totalSamples)

  // 1. 注入底鼓（低频体 + 弱锤头声）
  for (const t of kickTimes) {
    const start = Math.floor(t * sampleRate)
    const len = Math.floor(0.08 * sampleRate)
    for (let i = 0; i < len && start + i < totalSamples; i++) {
      const env = Math.exp(-i / (0.022 * sampleRate))
      const clickEnv = Math.exp(-i / (0.004 * sampleRate))
      drums[start + i] +=
        Math.sin((2 * Math.PI * 80 * i) / sampleRate) * env * 0.9 +
        Math.sin((2 * Math.PI * 1800 * i) / sampleRate) * clickEnv * 0.04
    }
  }

  // 2. 注入军鼓（800-4500Hz 中高频冲击 + 响弦泛音）
  for (const t of snareTimes) {
    const start = Math.floor(t * sampleRate)
    const len = Math.floor(0.09 * sampleRate)
    for (let i = 0; i < len && start + i < totalSamples; i++) {
      const env = Math.exp(-i / (0.025 * sampleRate))
      const tone =
        Math.sin((2 * Math.PI * 1050 * i) / sampleRate) * 0.45 +
        Math.sin((2 * Math.PI * 1950 * i) / sampleRate) * 0.40 +
        Math.sin((2 * Math.PI * 3200 * i) / sampleRate) * 0.30
      drums[start + i] += tone * env * 0.85
    }
  }

  // 3. 注入高频连续踩镲（6.5kHz，位于 4500Hz 截断线之上）
  if (hihatIntervalSec && hihatIntervalSec > 0) {
    const len = Math.floor(0.025 * sampleRate)
    for (let t = 0.25; t < durationSec - 0.25; t += hihatIntervalSec) {
      const start = Math.floor(t * sampleRate)
      for (let i = 0; i < len && start + i < totalSamples; i++) {
        const env = Math.exp(-i / (0.006 * sampleRate))
        drums[start + i] += Math.sin((2 * Math.PI * 6500 * i) / sampleRate) * env * 0.22
      }
    }
  }

  return drums
}

function createStemsFromDrums(drums: Float32Array, sampleRate: number): MonoStems {
  const len = drums.length
  return {
    drums,
    bass: new Float32Array(len),
    other: new Float32Array(len),
    vocals: new Float32Array(len),
    sampleRate,
  }
}

describe('AudioFeatureExtractor 军鼓提取调优', () => {
  it('在 120 BPM 摇滚底鼓 + 反拍军鼓 + 16 分高频踩镲下高召回提取军鼓且不误报踩镲', () => {
    const sampleRate = 22050
    const durationSec = 16
    const kickTimes: number[] = []
    const snareTimes: number[] = []

    // 120 BPM：拍长 0.5s，底鼓在 1/3 拍，军鼓在 2/4 拍
    for (let beat = 1; beat <= 30; beat++) {
      const t = beat * 0.5
      if (beat % 2 === 1) kickTimes.push(t)
      else snareTimes.push(t)
    }

    const drums = buildSyntheticDrums({
      sampleRate,
      durationSec,
      kickTimes,
      snareTimes,
      hihatIntervalSec: 0.125, // 16 分音符高频踩镲
    })

    const extractor = new AudioFeatureExtractor()
    const result = extractor.analyzeWithStems(createStemsFromDrums(drums, sampleRate), drums)
    const detectedSnares = result.snareOnsets ?? []

    // 计算对真实反拍军鼓的召回率（容差 ±60ms）
    let matched = 0
    for (const expected of snareTimes) {
      if (detectedSnares.some((d) => Math.abs(d - expected) <= 0.06)) {
        matched++
      }
    }
    const recall = matched / snareTimes.length

    expect(recall).toBeGreaterThanOrEqual(0.9)
    // 高频踩镲不应引发大量误报（总检出数不超过真实军鼓的 1.35 倍）
    expect(detectedSnares.length).toBeLessThanOrEqual(Math.ceil(snareTimes.length * 1.35))
  })

  it('抑制纯底鼓锤头高频串扰，同时保留真实的「底鼓 + 军鼓齐奏」点', () => {
    const sampleRate = 22050
    const durationSec = 12
    const kickTimes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    // 仅在 2.5s / 5.5s / 8.5s 有反拍军鼓，并在 6.0s 构造一次真实的底鼓 + 军鼓强齐奏
    const syncTime = 6.0
    const snareTimes = [2.5, 5.5, syncTime, 8.5]

    const drums = buildSyntheticDrums({
      sampleRate,
      durationSec,
      kickTimes,
      snareTimes,
    })

    const extractor = new AudioFeatureExtractor()
    const result = extractor.analyzeWithStems(createStemsFromDrums(drums, sampleRate), drums)
    const detectedSnares = result.snareOnsets ?? []

    // 真实齐奏点 6.0s 应被保留
    expect(detectedSnares.some((d) => Math.abs(d - syncTime) <= 0.06)).toBe(true)

    // 纯底鼓点（不含 6.0s）不应被大量误检为军鼓
    const pureKicks = kickTimes.filter((t) => t !== syncTime)
    const falseKickMatches = pureKicks.filter((k) =>
      detectedSnares.some((d) => Math.abs(d - k) <= 0.03),
    )
    expect(falseKickMatches.length).toBeLessThanOrEqual(1)
  })

  it('高速密集底鼓流（~116ms 间隔）不应触发多米诺链式丢峰，保持高召回率', () => {
    const sampleRate = 22050
    const durationSec = 10
    const kickTimes: number[] = []
    // 模拟 257 BPM 8 分高速连踩（2.0s ~ 6.0s，每 0.116s 一脚，共 34 脚）
    for (let t = 2.0; t <= 5.95; t += 0.116) {
      kickTimes.push(t)
    }

    const drums = buildSyntheticDrums({
      sampleRate,
      durationSec,
      kickTimes,
      snareTimes: [],
    })

    const extractor = new AudioFeatureExtractor()
    const detectedKicks = extractor.detectKickOnsets(drums, sampleRate)

    let matched = 0
    for (const expected of kickTimes) {
      if (detectedKicks.some((d) => Math.abs(d - expected) <= 0.045)) {
        matched++
      }
    }
    const recall = matched / kickTimes.length
    expect(recall).toBeGreaterThanOrEqual(0.85)
  })

  it('76 BPM 慢歌与 88 BPM 流行曲不应倍频误判，128 BPM 四拍曲保持准确不折半', () => {
    const sampleRate = 22050
    const durationSec = 24
    const extractor = new AudioFeatureExtractor()

    // 1. 76 BPM 抒情慢歌 + 8 分踩镲（152 BPM 间隔）→ 应锁定 ~76 BPM
    const slowBeat = 60 / 76
    const slowKicks: number[] = []
    const slowSnares: number[] = []
    for (let b = 1; b * slowBeat < durationSec - 0.5; b++) {
      if (b % 2 === 1) slowKicks.push(b * slowBeat)
      else slowSnares.push(b * slowBeat)
    }
    const slowDrums = buildSyntheticDrums({
      sampleRate,
      durationSec,
      kickTimes: slowKicks,
      snareTimes: slowSnares,
      hihatIntervalSec: slowBeat / 2,
    })
    const slowRes = extractor.analyzeWithStems(createStemsFromDrums(slowDrums, sampleRate), slowDrums)
    expect(Math.abs(slowRes.bpm - 76)).toBeLessThanOrEqual(1.5)

    // 2. 88 BPM 流行摇滚 + 8 分踩镲 → 应锁定 ~88 BPM（不倍频为 176）
    const midBeat = 60 / 88
    const midKicks: number[] = []
    const midSnares: number[] = []
    for (let b = 1; b * midBeat < durationSec - 0.5; b++) {
      if (b % 2 === 1) midKicks.push(b * midBeat)
      else midSnares.push(b * midBeat)
    }
    const midDrums = buildSyntheticDrums({
      sampleRate,
      durationSec,
      kickTimes: midKicks,
      snareTimes: midSnares,
      hihatIntervalSec: midBeat / 2,
    })
    const midRes = extractor.analyzeWithStems(createStemsFromDrums(midDrums, sampleRate), midDrums)
    expect(Math.abs(midRes.bpm - 88)).toBeLessThanOrEqual(1.5)

    // 3. 128 BPM 四拍舞曲（每拍底鼓 + 2/4 军鼓）→ 应锁定 ~128 BPM（不折半为 64）
    const danceBeat = 60 / 128
    const danceKicks: number[] = []
    const danceSnares: number[] = []
    for (let b = 1; b * danceBeat < durationSec - 0.5; b++) {
      danceKicks.push(b * danceBeat)
      if (b % 2 === 0) danceSnares.push(b * danceBeat)
    }
    const danceDrums = buildSyntheticDrums({
      sampleRate,
      durationSec,
      kickTimes: danceKicks,
      snareTimes: danceSnares,
    })
    const danceRes = extractor.analyzeWithStems(createStemsFromDrums(danceDrums, sampleRate), danceDrums)
    expect(Math.abs(danceRes.bpm - 128)).toBeLessThanOrEqual(1.5)

    // 4. 126 BPM 动次打次（1/3 拍底鼓 + 2/4 拍军鼓）→ 应锁定 ~126 BPM（不因 1 小节自相关折半为 63）
    const funkBeat = 60 / 126
    const funkKicks: number[] = []
    const funkSnares: number[] = []
    for (let b = 1; b * funkBeat < durationSec - 0.5; b++) {
      if (b % 2 === 1) funkKicks.push(b * funkBeat)
      else funkSnares.push(b * funkBeat)
    }
    const funkDrums = buildSyntheticDrums({
      sampleRate,
      durationSec,
      kickTimes: funkKicks,
      snareTimes: funkSnares,
    })
    const funkRes = extractor.analyzeWithStems(createStemsFromDrums(funkDrums, sampleRate), funkDrums)
    expect(Math.abs(funkRes.bpm - 126)).toBeLessThanOrEqual(1.5)

    // 5. 160 BPM 疾走流行（1/3 拍底鼓 + 2/4 拍军鼓）→ 应锁定 ~160 BPM（不折半为 80）
    const fastBeat = 60 / 160
    const fastKicks: number[] = []
    const fastSnares: number[] = []
    for (let b = 1; b * fastBeat < durationSec - 0.5; b++) {
      if (b % 2 === 1) fastKicks.push(b * fastBeat)
      else fastSnares.push(b * fastBeat)
    }
    const fastDrums = buildSyntheticDrums({
      sampleRate,
      durationSec,
      kickTimes: fastKicks,
      snareTimes: fastSnares,
    })
    const fastRes = extractor.analyzeWithStems(createStemsFromDrums(fastDrums, sampleRate), fastDrums)
    expect(Math.abs(fastRes.bpm - 160)).toBeLessThanOrEqual(1.5)
  })

  it('无鼓纯器乐曲仅有极微弱鼓轨串音时应置空幽灵底鼓/军鼓并回退混音轨测速', () => {
    const sampleRate = 22050
    const durationSec = 10
    const totalSamples = sampleRate * durationSec
    const piano = new Float32Array(totalSamples)
    const bleedDrums = new Float32Array(totalSamples)

    // 模拟 120 BPM 纯钢琴伴奏 + 2% 极微弱分离串音漏入 drums 轨
    for (let beat = 1; beat < 19; beat++) {
      const start = Math.floor(beat * 0.5 * sampleRate)
      const len = Math.floor(0.25 * sampleRate)
      for (let i = 0; i < len && start + i < totalSamples; i++) {
        const env = Math.exp(-i / (0.09 * sampleRate))
        const sample = Math.sin((2 * Math.PI * 523.25 * i) / sampleRate) * env * 0.6
        piano[start + i] += sample
        bleedDrums[start + i] += sample * 0.02
      }
    }

    const extractor = new AudioFeatureExtractor()
    const res = extractor.analyzeWithStems(
      {
        drums: bleedDrums,
        bass: new Float32Array(totalSamples),
        other: piano,
        vocals: new Float32Array(totalSamples),
        sampleRate,
      },
      piano,
    )

    expect(res.kickOnsets).toEqual([])
    expect(res.snareOnsets).toEqual([])
    expect(Math.abs(res.bpm - 120)).toBeLessThanOrEqual(1.5)
  })

  it('beats 微吸附窗口收紧至 ±25ms 后，相邻拍距误差严格稳定在 ≤50ms 内', () => {
    const sampleRate = 22050
    const durationSec = 16
    // 120 BPM（拍距 500ms），但故意在部分拍点附近 ±60ms 处制造离拍切分音，验证不会被硬拽变形
    const kickTimes: number[] = []
    const snareTimes: number[] = []
    for (let b = 1; b < 30; b++) {
      const t = b * 0.5
      kickTimes.push(t)
      if (b % 3 === 0) snareTimes.push(t + 0.065)
    }
    const drums = buildSyntheticDrums({ sampleRate, durationSec, kickTimes, snareTimes })
    const extractor = new AudioFeatureExtractor()
    const res = extractor.analyzeWithStems(createStemsFromDrums(drums, sampleRate), drums)

    const exp = 60 / res.bpm
    let maxErrMs = 0
    for (let i = 1; i < res.beats.length; i++) {
      maxErrMs = Math.max(maxErrMs, Math.abs(res.beats[i] - res.beats[i - 1] - exp) * 1000)
    }
    expect(maxErrMs).toBeLessThanOrEqual(52)
  })

  it('detectSegments 结合人声/鼓组入场线索能及时截断前奏，不再硬顶 24s 上限', () => {
    const extractor = new AudioFeatureExtractor()
    // 400 个 0.5s 窗口 = 200s 曲目：前 40s 舒缓低能量（0.2），后 160s 副歌高能量（0.8）
    const curve = Array.from({ length: 400 }, (_, i) => (i < 80 ? 0.2 : 0.8))

    const withoutCue = extractor.detectSegments(curve)
    expect(withoutCue[0].type).toBe('intro')
    expect(withoutCue[0].endTime).toBeGreaterThanOrEqual(20)

    // 人声在 9.0s 正式起唱 → intro 应在 9s 左右结束进入 verse
    const withCue = extractor.detectSegments(curve, 9.0)
    expect(withCue[0].type).toBe('intro')
    expect(withCue[0].endTime).toBeLessThanOrEqual(9.5)
    expect(withCue[1].type).toBe('verse')
  })

  it('精准提取吊镲重击 crashOnsets（屏蔽稳态踩镲）与贝斯律动 bassOnsets', () => {
    const sampleRate = 22050
    const durationSec = 12
    const kickTimes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    const snareTimes = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]
    const drums = buildSyntheticDrums({
      sampleRate,
      durationSec,
      kickTimes,
      snareTimes,
      hihatIntervalSec: 0.25,
    })

    // 在 4.0s 与 8.0s 注入两记真实宽频金属吊镲重击（5.2kHz~9.6kHz 多泛音长衰减爆发）
    const crashFreqs = [5210, 5690, 6170, 6730, 7280, 7840, 8390, 8960, 9520]
    for (const ct of [4.0, 8.0]) {
      const start = Math.floor(ct * sampleRate)
      const len = Math.floor(0.45 * sampleRate)
      for (let i = 0; i < len && start + i < drums.length; i++) {
        const env = Math.exp(-i / (0.14 * sampleRate))
        let splash = 0
        for (const f of crashFreqs) {
          splash += Math.sin((2 * Math.PI * f * i) / sampleRate)
        }
        drums[start + i] += (splash / crashFreqs.length) * env * 0.95
      }
    }

    // 合成干净贝斯轨（110Hz 拨弦起音，覆盖无鼓切分位置）
    const bass = new Float32Array(drums.length)
    const bassExpected = [1.25, 2.25, 3.25, 4.25, 5.25, 6.25, 7.25, 8.25, 9.25]
    for (const bt of bassExpected) {
      const start = Math.floor(bt * sampleRate)
      const len = Math.floor(0.22 * sampleRate)
      for (let i = 0; i < len && start + i < bass.length; i++) {
        const env = Math.exp(-i / (0.07 * sampleRate))
        bass[start + i] += Math.sin((2 * Math.PI * 110 * i) / sampleRate) * env * 0.75
      }
    }

    const mix = new Float32Array(drums.length)
    for (let i = 0; i < mix.length; i++) mix[i] = drums[i] * 0.6 + bass[i] * 0.4

    const extractor = new AudioFeatureExtractor()
    const res = extractor.analyzeWithStems(
      {
        drums,
        bass,
        other: new Float32Array(drums.length),
        vocals: new Float32Array(drums.length),
        sampleRate,
      },
      mix,
    )

    const crashes = res.crashOnsets ?? []
    expect(crashes.some((t) => Math.abs(t - 4.0) <= 0.12)).toBe(true)
    expect(crashes.some((t) => Math.abs(t - 8.0) <= 0.12)).toBe(true)
    // 稳态 0.25s 踩镲不应导致大量误报
    expect(crashes.length).toBeLessThanOrEqual(4)

    const bassHits = res.bassOnsets ?? []
    let bassMatched = 0
    for (const bt of bassExpected) {
      if (bassHits.some((t) => Math.abs(t - bt) <= 0.08)) bassMatched++
    }
    expect(bassMatched / bassExpected.length).toBeGreaterThanOrEqual(0.8)
  })

  it('开唱即炸场曲目（0.5~4s 连续快嘴人声）取消虚假 intro，纯器乐微弱串音不误报 vocalOnsets', () => {
    const sampleRate = 22050
    const durationSec = 24
    const len = sampleRate * durationSec
    const extractor = new AudioFeatureExtractor()

    // 1. 构造 0.5s 起每 0.25s 一个短促清晰唱字（类似《偶像》166 BPM 开头）
    const vocals = new Float32Array(len)
    const freqs = [330, 392, 440, 494, 523, 587]
    for (let k = 0; k < 48; k++) {
      const startSec = 0.5 + k * 0.25
      const start = Math.floor(startSec * sampleRate)
      const noteLen = Math.floor(0.14 * sampleRate)
      const f = freqs[k % freqs.length]
      for (let i = 0; i < noteLen && start + i < len; i++) {
        const env = Math.sin((Math.PI * i) / noteLen)
        vocals[start + i] += Math.sin((2 * Math.PI * f * i) / sampleRate) * 0.6 * env
      }
    }
    const drums = buildSyntheticDrums({
      sampleRate,
      durationSec,
      kickTimes: Array.from({ length: 44 }, (_, i) => 0.5 + i * 0.5),
      snareTimes: Array.from({ length: 22 }, (_, i) => 1.0 + i * 1.0),
    })
    const mix = new Float32Array(len)
    for (let i = 0; i < len; i++) mix[i] = vocals[i] * 0.55 + drums[i] * 0.45

    const vocalOpenRes = extractor.analyzeWithStems(
      { drums, bass: new Float32Array(len), other: new Float32Array(len), vocals, sampleRate },
      mix,
    )
    expect((vocalOpenRes.vocalOnsets ?? []).length).toBeGreaterThanOrEqual(16)
    expect((vocalOpenRes.vocalNotes ?? []).length).toBeGreaterThanOrEqual(16)
    expect(vocalOpenRes.segments[0]?.type).not.toBe('intro')

    // 2. 纯器乐微弱人声串音（仅 1% 振幅）应被 hasVocalPresence 拦截，输出空 vocalOnsets / vocalNotes
    const tinyBleed = new Float32Array(len)
    for (let i = 0; i < len; i++) tinyBleed[i] = vocals[i] * 0.01
    const instOnly = new Float32Array(len)
    for (let i = 0; i < len; i++) instOnly[i] = drums[i] * 0.8 + tinyBleed[i]

    const instRes = extractor.analyzeWithStems(
      { drums, bass: new Float32Array(len), other: drums, vocals: tinyBleed, sampleRate },
      instOnly,
    )
    expect(instRes.vocalOnsets).toEqual([])
    expect(instRes.vocalNotes).toEqual([])
  })

  it('中段桥段相位跳变的 128 BPM 摇滚曲与稀疏鼓点 72 BPM 抒情慢歌均不发生倍频/折半误判', () => {
    const sampleRate = 22050
    const extractor = new AudioFeatureExtractor()

    // 1. 60s 128 BPM 摇滚曲，30s 处发生半拍相位跳变（导致全曲全局相位互相抵消），滑窗一致性仍应锁回 ~128 BPM
    const rockDur = 60
    const beat128 = 60 / 128
    const rockKicks: number[] = []
    const rockSnares: number[] = []
    for (let t = 0.5; t < 29.0; t += beat128) {
      const idx = Math.round((t - 0.5) / beat128)
      if (idx % 2 === 0) rockKicks.push(t)
      else rockSnares.push(t)
    }
    // 30s 后偏移半拍，刻意让全局 Rayleigh 相位抵消
    const phaseShift = beat128 * 0.5
    for (let t = 30.0 + phaseShift; t < 59.0; t += beat128) {
      const idx = Math.round((t - (30.0 + phaseShift)) / beat128)
      if (idx % 2 === 0) rockKicks.push(t)
      else rockSnares.push(t)
    }
    const rockDrums = buildSyntheticDrums({
      sampleRate,
      durationSec: rockDur,
      kickTimes: rockKicks,
      snareTimes: rockSnares,
    })
    const rockRes = extractor.analyzeWithStems(createStemsFromDrums(rockDrums, sampleRate), rockDrums)
    expect(Math.abs(rockRes.bpm - 128)).toBeLessThanOrEqual(1.5)

    // 2. 60s 72 BPM 抒情慢歌（前 32s 静谧无鼓，后 28s 主拍底鼓/军鼓 + 偶发 8 分抢拍底鼓，全曲在 144 BPM 下每拍鼓点 < 0.90）→ 不应翻倍为 144 BPM
    const balladDur = 60
    const beat72 = 60 / 72
    const balladKicks: number[] = []
    const balladSnares: number[] = []
    for (let b = 0; 32 + b * beat72 < 58.5; b++) {
      const t = 32 + b * beat72
      balladKicks.push(t)
      if (b % 2 === 1) balladSnares.push(t)
      if (b % 2 === 0 && t + beat72 * 0.5 < 58.5) balladKicks.push(t + beat72 * 0.5)
    }
    const balladDrums = buildSyntheticDrums({
      sampleRate,
      durationSec: balladDur,
      kickTimes: balladKicks,
      snareTimes: balladSnares,
    })
    const balladRes = extractor.analyzeWithStems(createStemsFromDrums(balladDrums, sampleRate), balladDrums)
    expect(Math.abs(balladRes.bpm - 72)).toBeLessThanOrEqual(1.5)
  })
})
