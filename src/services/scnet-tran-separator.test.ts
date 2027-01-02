import fs from 'node:fs'
import path from 'node:path'
import { describe, it, expect, vi } from 'vitest'
import { createFftWorkspace } from '../dsp/dsp-fft.js'
import {
  ScnetTranSeparator,
  buildRectIstftInvEnvelope,
  istftMonoStemFromStereoSpec,
  reflectPad1D,
  stftChannelInto,
} from './scnet-tran-separator.js'
import { AudioFeatureExtractor, mixStereoToMono } from '../dsp/audio-feature-extractor.js'
import type { StereoPCM } from '../types.js'

const REAL_MODEL_PATH = path.resolve('./models/scnet-tran-core-2.75s-v1.onnx')

describe('ScnetTranSeparator STFT/iSTFT & Overlap-Add', () => {
  it('4096/1024 矩形窗 STFT -> iSTFT 往返重建误差小于 1e-5', () => {
    const nFft = 4096
    const hop = 1024
    const frames = 16
    const paddedLen = (frames - 1) * hop
    const validSamples = paddedLen - 581
    const freqs = nFft / 2 + 1
    const planeSize = freqs * frames

    const left = new Float32Array(paddedLen)
    const right = new Float32Array(paddedLen)
    for (let i = 0; i < validSamples; i++) {
      left[i] = 0.6 * Math.cos((2 * Math.PI * 440 * i) / 44100) + 0.25 * Math.sin((2 * Math.PI * 1320 * i) / 44100)
      right[i] = 0.4 * Math.sin((2 * Math.PI * 220 * i) / 44100)
    }

    const ws = createFftWorkspace(nFft)
    const padScratch = new Float32Array(paddedLen + nFft)
    const spec = new Float32Array(4 * planeSize)
    stftChannelInto(left, ws, hop, frames, padScratch, spec, 0, planeSize)
    stftChannelInto(right, ws, hop, frames, padScratch, spec, 2 * planeSize, 3 * planeSize)

    // 把输入频谱原样映射到第 0 轨（drums）的 L/R 通道
    const outSpec = new Float32Array(8 * planeSize * 2)
    const chStride = planeSize * 2
    for (let i = 0; i < planeSize; i++) {
      outSpec[i * 2] = spec[i]
      outSpec[i * 2 + 1] = spec[planeSize + i]
      outSpec[chStride + i * 2] = spec[2 * planeSize + i]
      outSpec[chStride + i * 2 + 1] = spec[3 * planeSize + i]
    }

    const invEnv = buildRectIstftInvEnvelope(nFft, hop, frames, validSamples)
    const accScratch = new Float32Array((frames - 1) * hop + nFft)
    const mono = new Float32Array(validSamples)
    istftMonoStemFromStereoSpec(outSpec, 0, ws, hop, frames, invEnv, accScratch, mono)

    let maxErr = 0
    for (let i = 0; i < validSamples; i++) {
      const expected = (left[i] + right[i]) * 0.5
      maxErr = Math.max(maxErr, Math.abs(mono[i] - expected))
    }
    expect(maxErr).toBeLessThan(1e-5)
  })

  it('reflectPad1D 在音频短于 padding 长度时安全折叠反射不越界', () => {
    const short = new Float32Array([1, 2, 3, 4])
    const padded = reflectPad1D(short, 6)
    expect(padded.length).toBe(16)
    for (let i = 0; i < padded.length; i++) {
      expect(Number.isFinite(padded[i])).toBe(true)
      expect(padded[i]).toBeGreaterThanOrEqual(1)
      expect(padded[i]).toBeLessThanOrEqual(4)
    }
    expect(Array.from(padded.subarray(6, 10))).toEqual([1, 2, 3, 4])
  })

  it('多段滑窗 Overlap-Add 在首尾非零边界、重叠区与 4 轨顺序映射上精确保持单位增益', async () => {
    const sampleRate = 22050
    const nFft = 256
    const hop = 64
    const frames = 20
    const chunkSamples = (frames - 1) * hop - 17 // 1199
    const totalLen = 3100 // 跨越多个 50% 重叠分片

    const left = new Float32Array(totalLen)
    const right = new Float32Array(totalLen)
    for (let i = 0; i < totalLen; i++) {
      left[i] = 0.8 * Math.cos((2 * Math.PI * 330 * i) / sampleRate)
      right[i] = 0.4 * Math.cos((2 * Math.PI * 330 * i) / sampleRate)
    }

    const weights = [0.4, 0.3, 0.2, 0.1] // drums, bass, other, vocals
    const separator = new ScnetTranSeparator({
      nFft,
      hopLength: hop,
      frames,
      chunkSamples,
      overlap: 0.5,
      idleReleaseMs: 0,
      customSpecRunner: async (spec, freqs, fCount) => {
        const planeSize = freqs * fCount
        const out = new Float32Array(8 * planeSize * 2)
        const chStride = planeSize * 2
        for (let s = 0; s < 4; s++) {
          const g = weights[s]
          const lBase = s * 2 * chStride
          const rBase = lBase + chStride
          for (let i = 0; i < planeSize; i++) {
            out[lBase + i * 2] = spec[i] * g
            out[lBase + i * 2 + 1] = spec[planeSize + i] * g
            out[rBase + i * 2] = spec[2 * planeSize + i] * g
            out[rBase + i * 2 + 1] = spec[3 * planeSize + i] * g
          }
        }
        return out
      },
    })

    const progressMarks: number[] = []
    const stems = await separator.separateToMonoStems({ left, right, sampleRate }, (r) => progressMarks.push(r))

    expect(progressMarks.length).toBeGreaterThanOrEqual(4)
    expect(progressMarks[progressMarks.length - 1]).toBe(1)

    let maxErr = 0
    for (let i = 0; i < totalLen; i++) {
      const expectedMono = (left[i] + right[i]) * 0.5
      maxErr = Math.max(
        maxErr,
        Math.abs(stems.drums[i] - expectedMono * 0.4),
        Math.abs(stems.bass[i] - expectedMono * 0.3),
        Math.abs(stems.other[i] - expectedMono * 0.2),
        Math.abs(stems.vocals[i] - expectedMono * 0.1),
      )
    }
    expect(maxErr).toBeLessThan(1e-4)
  })

  it('非 cpu 后端抛出运行时错误时自动释放会话并切 cpu 续跑成功', async () => {
    const nFft = 256
    const hop = 64
    const frames = 10
    const chunkSamples = (frames - 1) * hop - 8
    let calls = 0

    const separator = new ScnetTranSeparator({
      provider: 'webgpu',
      nFft,
      hopLength: hop,
      frames,
      chunkSamples,
      overlap: 0.5,
      idleReleaseMs: 0,
      customSpecRunner: async (_spec, freqs, fCount) => {
        calls++
        const out = new Float32Array(8 * freqs * fCount * 2)
        if (calls === 1) {
          throw new Error('WebGPU error scope failed. [Invalid Buffer]')
        }
        return out
      },
    })

    const releaseSpy = vi.spyOn(separator, 'release')
    const pcm: StereoPCM = {
      left: new Float32Array(chunkSamples),
      right: new Float32Array(chunkSamples),
      sampleRate: 22050,
    }

    const stems = await separator.separateToMonoStems(pcm)
    expect(calls).toBeGreaterThanOrEqual(2)
    expect(releaseSpy).toHaveBeenCalledTimes(1)
    expect(separator.getStatus().id).toBe('scnet-tran')
    expect(separator.getStatus().providers).toEqual(['cpu'])
    expect(separator.getStatus().fallbackReason).toContain('webgpu runtime error')
    expect(stems.drums.length).toBe(chunkSamples)
  })

  it('非 cpu 后端输出 NaN 时自动降级 cpu 续跑，且 cpu 模式不因高电平波形误报 500', async () => {
    const nFft = 256
    const hop = 64
    const frames = 10
    const chunkSamples = (frames - 1) * hop - 8
    let calls = 0

    const separator = new ScnetTranSeparator({
      provider: 'dml',
      nFft,
      hopLength: hop,
      frames,
      chunkSamples,
      overlap: 0.5,
      idleReleaseMs: 0,
      customSpecRunner: async (_spec, freqs, fCount) => {
        calls++
        const out = new Float32Array(8 * freqs * fCount * 2)
        if (calls === 1) {
          out.fill(Number.NaN)
          return out
        }
        // 第二次已在 cpu 上运行，返回 DC 峰值 > 10.0 的高电平信号验证不会误抛异常
        out[0] = 200
        return out
      },
    })

    const pcm: StereoPCM = {
      left: new Float32Array(chunkSamples),
      right: new Float32Array(chunkSamples),
      sampleRate: 22050,
    }

    const stems = await separator.separateToMonoStems(pcm)
    expect(calls).toBeGreaterThanOrEqual(2)
    expect(separator.getStatus().providers).toEqual(['cpu'])
    expect(separator.getStatus().fallbackReason).toContain('dml numerical overflow')
    expect(stems.drums.length).toBe(chunkSamples)
  })

  it('模型文件缺失时直接报错，不将加速后端永久降级为 cpu', async () => {
    const separator = new ScnetTranSeparator({
      modelPath: './models/definitely-missing-scnet.onnx',
      provider: 'webgpu',
      idleReleaseMs: 0,
    })
    const pcm: StereoPCM = {
      left: new Float32Array(128),
      right: new Float32Array(128),
      sampleRate: 44100,
    }

    await expect(separator.separateToMonoStems(pcm)).rejects.toThrow('ONNX model not found')
    expect(separator.getStatus().providers).toEqual(['webgpu', 'cpu'])
    expect(separator.getStatus().fallbackReason).toBeUndefined()
  })

  it.skipIf(!fs.existsSync(REAL_MODEL_PATH))(
    '真实 scnet-tran-core-2.75s-v1.onnx 端到端分轨与特征提取冒烟验证',
    async () => {
      const sampleRate = 44100
      const totalSamples = Math.floor(sampleRate * 3.0) // 3 秒合成测试音频
      const left = new Float32Array(totalSamples)
      const right = new Float32Array(totalSamples)
      for (let i = 0; i < totalSamples; i++) {
        // 混合 80Hz 脉冲底鼓 + 440Hz 旋律正弦波
        const t = i / sampleRate
        const kickEnv = Math.exp(-((t % 0.5) * 28))
        const kick = Math.sin(2 * Math.PI * 80 * t) * kickEnv * 0.5
        const tone = Math.sin(2 * Math.PI * 440 * t) * 0.25
        left[i] = kick + tone
        right[i] = kick + tone
      }

      const separator = new ScnetTranSeparator({
        modelPath: REAL_MODEL_PATH,
        provider: 'cpu',
        overlap: 0.25,
        idleReleaseMs: 0,
      })

      try {
        const stems = await separator.separateToMonoStems({ left, right, sampleRate })
        expect(stems.drums.length).toBe(totalSamples)
        expect(stems.bass.length).toBe(totalSamples)
        expect(stems.other.length).toBe(totalSamples)
        expect(stems.vocals.length).toBe(totalSamples)

        // 验证输出全部有限且存在有效能量
        let maxAbs = 0
        for (let i = 0; i < totalSamples; i += 17) {
          const sum = stems.drums[i] + stems.bass[i] + stems.other[i] + stems.vocals[i]
          expect(Number.isFinite(sum)).toBe(true)
          maxAbs = Math.max(maxAbs, Math.abs(sum))
        }
        expect(maxAbs).toBeGreaterThan(0.1)
        expect(maxAbs).toBeLessThan(3.0)

        const extractor = new AudioFeatureExtractor()
        const analysis = extractor.analyzeWithStems(stems, mixStereoToMono({ left, right, sampleRate }))
        expect(analysis.duration).toBeCloseTo(3.0, 1)
        expect(analysis.sampleRate).toBe(sampleRate)
      } finally {
        await separator.release()
      }
    },
    60_000,
  )
})
