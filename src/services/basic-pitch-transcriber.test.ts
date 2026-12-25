import { describe, it, expect } from 'vitest'
import {
  BASIC_PITCH_FRAMES_PER_WINDOW,
  BASIC_PITCH_MIDI_OFFSET,
  BASIC_PITCH_NUM_KEYS,
  BasicPitchTranscriber,
  collapseOtherNotesForRhythmGame,
  decodePolyphonicNotes,
  resampleToBasicPitchRate,
} from './basic-pitch-transcriber.js'

describe('BasicPitchTranscriber', () => {
  it('将 44100Hz 精确 2 倍均值降采样至 22050Hz', () => {
    const src = new Float32Array([0.2, 0.6, -0.4, 0.0, 1.0, 1.0])
    const ds = resampleToBasicPitchRate(src, 44100)
    expect(ds.length).toBe(3)
    expect(ds[0]).toBeCloseTo(0.4, 5)
    expect(ds[1]).toBeCloseTo(-0.2, 5)
    expect(ds[2]).toBeCloseTo(1.0, 5)
  })

  it('decodePolyphonicNotes 准确解码起音、持续时长与半音去重', () => {
    const totalFrames = 120
    const frames = new Float32Array(totalFrames * BASIC_PITCH_NUM_KEYS)
    const onsets = new Float32Array(totalFrames * BASIC_PITCH_NUM_KEYS)

    // 在帧 20 放置 C4 (MIDI 60 -> key 39)，持续 25 帧 (~0.29s)
    const c4Key = 60 - BASIC_PITCH_MIDI_OFFSET
    onsets[20 * BASIC_PITCH_NUM_KEYS + c4Key] = 0.85
    for (let f = 20; f < 45; f++) {
      frames[f * BASIC_PITCH_NUM_KEYS + c4Key] = 0.78
      // 相邻半音 C#4 存在微弱漏声（不应重复生成音符）
      frames[f * BASIC_PITCH_NUM_KEYS + c4Key + 1] = 0.45
    }

    // 在帧 60 放置短于最短时长的 3 帧瞬态噪声（应被过滤）
    const g4Key = 67 - BASIC_PITCH_MIDI_OFFSET
    onsets[60 * BASIC_PITCH_NUM_KEYS + g4Key] = 0.80
    for (let f = 60; f < 63; f++) {
      frames[f * BASIC_PITCH_NUM_KEYS + g4Key] = 0.70
    }

    const notes = decodePolyphonicNotes(frames, onsets, totalFrames, {
      onsetThreshold: 0.65,
      frameThreshold: 0.40,
      minNoteDurationSec: 0.10,
    })

    expect(notes).toHaveLength(1)
    expect(notes[0].midi).toBe(60)
    expect(notes[0].duration).toBeGreaterThanOrEqual(0.25)
    expect(notes[0].velocity).toBeCloseTo(0.85, 2)
  })

  it('collapseOtherNotesForRhythmGame 执行 Top-Line 和弦折叠并过滤主奏后的低八度残余', () => {
    const collapsed = collapseOtherNotesForRhythmGame([
      // 同一拍三和弦 C4 + E4 + G4 -> 折叠为主旋律 G4 且标记 chord: true
      { time: 1.0, duration: 0.25, midi: 60, velocity: 0.72 },
      { time: 1.01, duration: 0.24, midi: 64, velocity: 0.75 },
      { time: 1.02, duration: 0.26, midi: 67, velocity: 0.82 },
      // 紧随明亮主奏 80ms 后的低八度根音 A2 (MIDI 45 < 48) -> 应被过滤防阶梯回跳
      { time: 1.10, duration: 0.20, midi: 45, velocity: 0.68 },
      // 间隔充足后的独立低音 A2 -> 应保留
      { time: 1.50, duration: 0.30, midi: 45, velocity: 0.75 },
    ])

    expect(collapsed).toHaveLength(2)
    expect(collapsed[0]).toMatchObject({ midi: 67, chord: true })
    expect(collapsed[1]).toMatchObject({ time: 1.5, midi: 45 })
    expect(collapsed[1].chord).toBeUndefined()
  })

  it('通过 customRunner 滑窗拼接完整转录并支持缺失模型时静默降级', async () => {
    // 1. 缺失模型路径时优雅降级返回空数组
    const disabled = new BasicPitchTranscriber({ modelPath: './models/does-not-exist.onnx' })
    expect(disabled.isReady()).toBe(false)
    expect(await disabled.transcribe(new Float32Array(44100), 44100)).toEqual([])

    // 2. 注入 mock 滑窗推理器，验证裁边拼接与坐标对齐
    const keyE4 = 64 - BASIC_PITCH_MIDI_OFFSET
    const transcriber = new BasicPitchTranscriber({
      customRunner: async () => {
        const frames = new Float32Array(BASIC_PITCH_FRAMES_PER_WINDOW * BASIC_PITCH_NUM_KEYS)
        const onsets = new Float32Array(BASIC_PITCH_FRAMES_PER_WINDOW * BASIC_PITCH_NUM_KEYS)
        // 在每窗有效区内部（第 40 帧）注入一次清晰起音与 20 帧延音
        onsets[40 * BASIC_PITCH_NUM_KEYS + keyE4] = 0.88
        for (let f = 40; f < 60; f++) {
          frames[f * BASIC_PITCH_NUM_KEYS + keyE4] = 0.75
        }
        return { frames, onsets }
      },
    })

    const notes = await transcriber.transcribe(new Float32Array(44100 * 3), 44100)
    expect(notes.length).toBeGreaterThanOrEqual(1)
    expect(notes[0].midi).toBe(64)
  })
})
