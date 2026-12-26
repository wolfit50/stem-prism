import { describe, it, expect } from 'vitest'
import { extractVocalNotes, hzToNormalizedVocalPitch } from './vocal-pitch-tracker.js'

/**
 * 合成带泛音的拟真人声测试信号（基频 + 2 次/3 次谐波），支持静音间歇与短促噪声
 */
function addVocalSegment(
  buf: Float32Array,
  sampleRate: number,
  startSec: number,
  durationSec: number,
  freqHz: number,
  amp = 0.5,
): void {
  const start = Math.floor(startSec * sampleRate)
  const len = Math.floor(durationSec * sampleRate)
  const fade = Math.min(Math.floor(0.015 * sampleRate), len >> 2)
  for (let i = 0; i < len && start + i < buf.length; i++) {
    let env = 1
    if (i < fade) env = i / Math.max(1, fade)
    else if (i > len - fade) env = (len - i) / Math.max(1, fade)
    const phase = (2 * Math.PI * freqHz * i) / sampleRate
    // 叠加基频与 2/3 次泛音，验证 YIN 不会误判到倍频
    const wave = Math.sin(phase) * 0.65 + Math.sin(phase * 2) * 0.25 + Math.sin(phase * 3) * 0.1
    buf[start + i] += wave * amp * env
  }
}

describe('extractVocalNotes (YIN F0)', () => {
  it('精准提取多段不同音高的人声延音，验证起止时间与对数音高单调递增', () => {
    const sampleRate = 44100
    const durationSec = 7
    const vocals = new Float32Array(sampleRate * durationSec)

    // 3 段清晰的人声乐句：A3 (220Hz, 0.9s)、A4 (440Hz, 1.2s)、E5 (659.25Hz, 0.8s)
    addVocalSegment(vocals, sampleRate, 0.5, 0.9, 220)
    addVocalSegment(vocals, sampleRate, 2.2, 1.2, 440)
    addVocalSegment(vocals, sampleRate, 4.4, 0.8, 659.25)
    // 插入一段过短的 0.08s 气声碎片（应被 0.14s 阈值过滤）
    addVocalSegment(vocals, sampleRate, 6.0, 0.08, 330)

    const notes = extractVocalNotes(vocals, sampleRate)
    expect(notes).toHaveLength(3)

    // 校验每段起音与持续时长误差在 ±0.10s 内
    expect(Math.abs(notes[0].time - 0.5)).toBeLessThanOrEqual(0.1)
    expect(Math.abs(notes[0].duration - 0.9)).toBeLessThanOrEqual(0.12)
    expect(Math.abs(notes[1].time - 2.2)).toBeLessThanOrEqual(0.1)
    expect(Math.abs(notes[1].duration - 1.2)).toBeLessThanOrEqual(0.12)
    expect(Math.abs(notes[2].time - 4.4)).toBeLessThanOrEqual(0.1)
    expect(Math.abs(notes[2].duration - 0.8)).toBeLessThanOrEqual(0.12)

    // 校验估计音高与理论对数基频误差 < 0.03（约 1 半音以内）且严格递增
    expect(Math.abs(notes[0].pitch - hzToNormalizedVocalPitch(220))).toBeLessThan(0.03)
    expect(Math.abs(notes[1].pitch - hzToNormalizedVocalPitch(440))).toBeLessThan(0.03)
    expect(Math.abs(notes[2].pitch - hzToNormalizedVocalPitch(659.25))).toBeLessThan(0.03)
    expect(notes[0].pitch).toBeLessThan(notes[1].pitch)
    expect(notes[1].pitch).toBeLessThan(notes[2].pitch)
  })

  it('在纯静音或极低底噪输入下返回空数组', () => {
    const sampleRate = 22050
    const silent = new Float32Array(sampleRate * 3)
    expect(extractVocalNotes(silent, sampleRate)).toEqual([])
  })

  it('连续音高阶梯跳变时能准确切分为独立音符而非合并成一条长条', () => {
    const sampleRate = 22050
    const vocals = new Float32Array(sampleRate * 3)
    // 无静音间歇的连续跳音：261.6Hz (C4, 0.8s) 紧接 392Hz (G4, 0.8s)
    addVocalSegment(vocals, sampleRate, 0.4, 0.8, 261.63)
    addVocalSegment(vocals, sampleRate, 1.2, 0.8, 392.0)

    const notes = extractVocalNotes(vocals, sampleRate)
    expect(notes.length).toBeGreaterThanOrEqual(2)
    expect(Math.abs(notes[0].pitch - hzToNormalizedVocalPitch(261.63))).toBeLessThan(0.03)
    expect(Math.abs(notes[notes.length - 1].pitch - hzToNormalizedVocalPitch(392.0))).toBeLessThan(0.03)
  })

  it('能捕捉 0.18s 快速 8 分唱字，同时过滤 0.08s 短促气声碎片', () => {
    const sampleRate = 22050
    const vocals = new Float32Array(sampleRate * 4)
    // 模拟 140 BPM 快唱：3 个 0.18s 短音节 + 1 个 0.08s 气声碎片
    addVocalSegment(vocals, sampleRate, 0.5, 0.18, 293.66)
    addVocalSegment(vocals, sampleRate, 0.9, 0.18, 329.63)
    addVocalSegment(vocals, sampleRate, 1.3, 0.18, 392.0)
    addVocalSegment(vocals, sampleRate, 2.5, 0.08, 440.0)

    const notes = extractVocalNotes(vocals, sampleRate)
    expect(notes).toHaveLength(3)
    expect(notes[0].pitch).toBeLessThan(notes[1].pitch)
    expect(notes[1].pitch).toBeLessThan(notes[2].pitch)
  })
})
