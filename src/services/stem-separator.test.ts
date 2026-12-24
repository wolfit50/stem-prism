import { describe, it, expect } from 'vitest'
import { StemSeparator } from './stem-separator.js'
import { AudioFeatureExtractor, mixStereoToMono } from '../dsp/audio-feature-extractor.js'
import type { MonoStems, StereoPCM } from '../types.js'

describe('StemSeparator Overlap-Add & AudioFeatureExtractor stems', () => {
  it('多段滑窗 Overlap-Add 精确保持单位增益且无接缝失真', async () => {
    const sampleRate = 22050
    const segLen = 4096
    const totalLen = 11_000 // 跨越 4 个 25% 重叠切片
    const left = new Float32Array(totalLen)
    const right = new Float32Array(totalLen)
    for (let i = 0; i < totalLen; i++) {
      left[i] = Math.sin((2 * Math.PI * 440 * i) / sampleRate)
      right[i] = Math.sin((2 * Math.PI * 440 * i) / sampleRate)
    }

    // 恒等分轨 Mock：把输入按固定比例分配给 4 条分轨（drums=0.4, bass=0.3, other=0.2, vocals=0.1）
    const weights = [0.4, 0.3, 0.2, 0.1]
    const separator = new StemSeparator({
      segmentSamples: segLen,
      overlap: 0.25,
      customRunner: async (input, len) => {
        const out = new Float32Array(4 * 2 * len)
        for (let s = 0; s < 4; s++) {
          const base = s * 2 * len
          const g = weights[s]
          for (let i = 0; i < len; i++) {
            out[base + i] = input[i] * g
            out[base + len + i] = input[len + i] * g
          }
        }
        return out
      },
    })

    const progressMarks: number[] = []
    const stems = await separator.separateToMonoStems({ left, right, sampleRate }, (r) => progressMarks.push(r))

    expect(progressMarks.length).toBeGreaterThanOrEqual(3)
    expect(progressMarks[progressMarks.length - 1]).toBe(1)

    // 检查全曲（含重叠边界与末尾）重建误差 < 1e-5
    let maxErr = 0
    for (let i = 0; i < totalLen; i++) {
      const expected = left[i]
      maxErr = Math.max(
        maxErr,
        Math.abs(stems.drums[i] - expected * 0.4),
        Math.abs(stems.bass[i] - expected * 0.3),
        Math.abs(stems.other[i] - expected * 0.2),
        Math.abs(stems.vocals[i] - expected * 0.1),
      )
    }
    expect(maxErr).toBeLessThan(1e-5)
  })

  it('analyzeWithStems 能从分离后的鼓/人声/贝斯轨精准提取各自特征', () => {
    const sampleRate = 22050
    const durationSec = 10
    const totalSamples = sampleRate * durationSec
    const drums = new Float32Array(totalSamples)
    const vocals = new Float32Array(totalSamples)
    const bass = new Float32Array(totalSamples)
    const other = new Float32Array(totalSamples)

    // 120 BPM 底鼓在 drums 轨
    for (let t = 0.5; t < durationSec - 0.5; t += 0.5) {
      const s = Math.floor(t * sampleRate)
      for (let i = 0; i < 1000 && s + i < totalSamples; i++) {
        drums[s + i] += Math.sin((2 * Math.PI * 80 * i) / sampleRate) * (1 - i / 1000) * 0.9
      }
    }
    // 人声旋律在 vocals 轨（每 0.5s 交替 600Hz / 1800Hz）
    for (let i = 0; i < totalSamples; i++) {
      const step = Math.floor((i / sampleRate) / 0.5)
      const freq = step % 2 === 0 ? 600 : 1800
      vocals[i] = Math.sin((2 * Math.PI * freq * i) / sampleRate) * 0.5
    }
    // 贝斯持续低频在 bass 轨
    for (let i = 0; i < totalSamples; i++) {
      bass[i] = Math.sin((2 * Math.PI * 65 * i) / sampleRate) * 0.4
    }

    const stems: MonoStems = { drums, bass, other, vocals, sampleRate }
    const stereo: StereoPCM = {
      left: new Float32Array(totalSamples),
      right: new Float32Array(totalSamples),
      sampleRate,
    }
    for (let i = 0; i < totalSamples; i++) {
      const v = drums[i] + vocals[i] + bass[i] + other[i]
      stereo.left[i] = v
      stereo.right[i] = v
    }

    const extractor = new AudioFeatureExtractor()
    const result = extractor.analyzeWithStems(stems, mixStereoToMono(stereo))

    expect(result.analysisEngine).toBe('demucs-onnx-v1')
    expect(Math.abs(result.bpm - 120)).toBeLessThanOrEqual(1.0)
    expect((result.kickOnsets ?? []).length).toBeGreaterThanOrEqual(10)
    expect((result.melodyOnsets ?? []).length).toBeGreaterThanOrEqual(8)
    expect((result.lowEnergyCurve ?? []).length).toBeGreaterThanOrEqual(15)
    expect(result.spectralFlux).toEqual([])
  })
})
