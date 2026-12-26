import { describe, it, expect, vi } from 'vitest'
import { StemSeparator, resolveExecutionProviders } from './stem-separator.js'
import { AudioFeatureExtractor, mixStereoToMono } from '../dsp/audio-feature-extractor.js'
import type { MonoStems, StereoPCM } from '../types.js'

describe('StemSeparator Overlap-Add & AudioFeatureExtractor stems', () => {
  it('多段滑窗 Overlap-Add 在首尾非零边界与重叠区均精确保持单位增益', async () => {
    const sampleRate = 22050
    const segLen = 4096
    const totalLen = 11_000 // 跨越 4 个 25% 重叠切片
    const left = new Float32Array(totalLen)
    const right = new Float32Array(totalLen)
    // 使用 cos 确保 i=0 处为 1.0（非零），直接回归验证首尾边界不会被误衰减
    for (let i = 0; i < totalLen; i++) {
      left[i] = Math.cos((2 * Math.PI * 440 * i) / sampleRate)
      right[i] = Math.cos((2 * Math.PI * 440 * i) / sampleRate)
    }

    // 恒等分轨 Mock：把输入按固定比例分配给 4 条分轨（drums=0.4, bass=0.3, other=0.2, vocals=0.1）
    const weights = [0.4, 0.3, 0.2, 0.1]
    const separator = new StemSeparator({
      segmentSamples: segLen,
      overlap: 0.25,
      idleReleaseMs: 0,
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

    // 明确校验首尾采样点未发生衰减
    expect(Math.abs(stems.drums[0] - 0.4)).toBeLessThan(1e-5)
    expect(Math.abs(stems.drums[totalLen - 1] - left[totalLen - 1] * 0.4)).toBeLessThan(1e-5)

    // 检查全曲（含首尾与重叠边界）重建误差 < 1e-5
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

  it('新推理开始时会取消旧空闲释放定时器，不会在长推理中途调用 release', async () => {
    vi.useFakeTimers()
    try {
      let resolveSecondChunk!: (v: Float32Array) => void
      let callCount = 0
      const segLen = 256
      const separator = new StemSeparator({
        segmentSamples: segLen,
        idleReleaseMs: 50,
        customRunner: async (_input, len) => {
          callCount++
          if (callCount === 1) return new Float32Array(4 * 2 * len)
          return new Promise<Float32Array>((resolve) => {
            resolveSecondChunk = resolve
          })
        },
      })
      const releaseSpy = vi.spyOn(separator, 'release')
      const pcm: StereoPCM = {
        left: new Float32Array(segLen),
        right: new Float32Array(segLen),
        sampleRate: 22050,
      }

      // 第一次推理完成，启动 50ms 空闲定时器
      await separator.separateToMonoStems(pcm)
      await vi.advanceTimersByTimeAsync(30)
      expect(releaseSpy).not.toHaveBeenCalled()

      // 第 30ms 启动第二次长推理，超过原 50ms 截止点后仍不应触发 release
      const secondPromise = separator.separateToMonoStems(pcm)
      await vi.advanceTimersByTimeAsync(100)
      expect(releaseSpy).not.toHaveBeenCalled()

      // 第二次推理完成后再空闲 50ms 才应触发 release
      resolveSecondChunk(new Float32Array(4 * 2 * segLen))
      await secondPromise
      await vi.advanceTimersByTimeAsync(50)
      expect(releaseSpy).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('环境变量留空时回退到默认 overlap 与 idleReleaseMs', () => {
    const prevOverlap = process.env.DEMUCS_OVERLAP
    const prevIdle = process.env.DEMUCS_IDLE_RELEASE_MS
    try {
      process.env.DEMUCS_OVERLAP = ''
      process.env.DEMUCS_IDLE_RELEASE_MS = '   '
      const sep = new StemSeparator({ provider: 'cpu' })
      const st = sep.getStatus()
      expect(st.overlap).toBe(0.25)
      expect(st.idleReleaseMs).toBe(120_000)
    } finally {
      if (prevOverlap === undefined) delete process.env.DEMUCS_OVERLAP
      else process.env.DEMUCS_OVERLAP = prevOverlap
      if (prevIdle === undefined) delete process.env.DEMUCS_IDLE_RELEASE_MS
      else process.env.DEMUCS_IDLE_RELEASE_MS = prevIdle
    }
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

  it('硬件加速后端出现数值溢出或 NaN 时能被数值健康自检识别', () => {
    const sep = new StemSeparator({ provider: 'dml' })
    const saneCheck = (sep as unknown as { isOutputNumericallySane(d: Float32Array): boolean })
      .isOutputNumericallySane.bind(sep)

    const valid = new Float32Array(8192)
    valid.fill(0.42)
    expect(saneCheck(valid)).toBe(true)

    const overflow = new Float32Array(8192)
    overflow.fill(25000)
    expect(saneCheck(overflow)).toBe(false)

    const nanBuf = new Float32Array(8192)
    nanBuf[0] = Number.NaN
    expect(saneCheck(nanBuf)).toBe(false)
  })

  it('resolveExecutionProviders 在 Windows 下优先启用 webgpu 并在显式指定时正确映射', () => {
    expect(resolveExecutionProviders('auto', 'win32')).toEqual(['webgpu', 'dml', 'cpu'])
    expect(resolveExecutionProviders('webgpu', 'win32')).toEqual(['webgpu', 'cpu'])
    expect(resolveExecutionProviders('dml', 'win32')).toEqual(['dml', 'cpu'])
    expect(resolveExecutionProviders('cpu', 'win32')).toEqual(['cpu'])
  })

  it('非 cpu 后端抛出运行时错误（如 WebGPU Invalid Buffer）时自动释放会话并切 cpu 续跑成功', async () => {
    const segLen = 256
    let calls = 0
    const separator = new StemSeparator({
      provider: 'webgpu',
      segmentSamples: segLen,
      idleReleaseMs: 0,
      customRunner: async (_input, len) => {
        calls++
        if (calls === 1) {
          throw new Error('WebGPU error scope failed. type=2. [Invalid Buffer (unlabeled)]')
        }
        const out = new Float32Array(4 * 2 * len)
        out.fill(0.25)
        return out
      },
    })
    const releaseSpy = vi.spyOn(separator, 'release')
    const pcm: StereoPCM = {
      left: new Float32Array(segLen),
      right: new Float32Array(segLen),
      sampleRate: 22050,
    }

    const stems = await separator.separateToMonoStems(pcm)
    expect(calls).toBe(2)
    expect(releaseSpy).toHaveBeenCalledTimes(1)
    expect(separator.getStatus().providers).toEqual(['cpu'])
    expect(separator.getStatus().fallbackReason).toContain('webgpu runtime error')
    expect(stems.drums[0]).toBeCloseTo(0.25, 4)
  })
})
