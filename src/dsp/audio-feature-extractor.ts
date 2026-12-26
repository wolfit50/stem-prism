import type { AnalysisResult, MonoStems, Segment, StereoPCM } from '../types.js'
import { decodeToStereoPCM, mixStereoToMono } from './audio-decoder.js'
import {
  computeEnergyCurve,
  detectBassOnsets,
  detectCrashOnsets,
  detectKickOnsets,
  detectOnsetsFromSpectral,
  extractSpectralFeatures,
  maxValue,
  pickAdaptivePeaks,
  quantileSorted,
} from './dsp-fft.js'
import { detectBeatsFromOnsets, detectBPM, detectSegments } from './dsp-rhythm.js'
import {
  blendPitchCentroids,
  filterSnareOnsetsAgainstKicks,
  hasBassPresence,
  hasDrumPresence,
  hasVocalPresence,
  mergeVocalAndOtherOnsets,
  resolveIntroCueSec,
} from './stem-fusion.js'
import { extractVocalNotes } from './vocal-pitch-tracker.js'

export { maxValue, mixStereoToMono, quantileSorted }

/**
 * =========================================================================
 * 自包含音频解码与分轨特征提取门面 (AudioFeatureExtractor)
 * =========================================================================
 * - 用途：编排 audio-decoder（立体声解码）、dsp-fft（共享 FFT 频谱与滤波）、
 *   dsp-rhythm（BPM/拍点/段落，与 beat-journey 同构）、stem-fusion（分轨特征清洗融合）
 *   与 vocal-pitch-tracker（人声音高追踪），输出与 Beat Journey 完全兼容的 AnalysisResult
 * - 输入：音频文件路径或 HTDemucs 4 轨 MonoStems + 混音单声道 PCM
 * - 输出：StereoPCM 或标准 AnalysisResult
 * =========================================================================
 */
export class AudioFeatureExtractor {
  private readonly ffmpegBin: string

  constructor(ffmpegBin = process.env.FFMPEG_PATH?.trim() || 'ffmpeg') {
    this.ffmpegBin = ffmpegBin
  }

  /**
   * 用 FFmpeg 将原始音频文件解码为 44.1kHz 立体声 Planar Float32 PCM
   */
  decodeToStereoPCM(filePath: string, sampleRate = 44100): Promise<StereoPCM> {
    return decodeToStereoPCM(filePath, sampleRate, this.ffmpegBin)
  }

  /**
   * 基于 HTDemucs 4 条干净分轨提取高精度节奏、旋律、音高与段落特征
   */
  analyzeWithStems(stems: MonoStems, mixMono: Float32Array): AnalysisResult {
    const sampleRate = stems.sampleRate
    const duration = mixMono.length / sampleRate

    // 1. 混音总能量（稍后结合人声/鼓组入场线索切分段落）
    const energyCurve = computeEnergyCurve(mixMono, sampleRate, 0.5)

    // 2. 鼓组轨：先按 p95 能量比判定是否存在真实鼓组，避免纯钢琴等无鼓曲把极弱分离串音放大为幽灵鼓点
    const mixSpectral = extractSpectralFeatures(mixMono, sampleRate)
    const drumSpectral = extractSpectralFeatures(stems.drums, sampleRate)
    const hasRealDrums = hasDrumPresence(drumSpectral.rms, mixSpectral.rms)
    const kickOnsets = hasRealDrums ? detectKickOnsets(stems.drums, sampleRate) : []
    const rawSnareOnsets = hasRealDrums
      ? pickAdaptivePeaks(
          drumSpectral.snareFlux,
          drumSpectral.sampleRate,
          drumSpectral.hopSize,
          {
            windowSize: 16,
            localMultiplier: 1.45,
            globalMultiplier: 0.30,
            minIntervalSec: 0.16,
          },
        )
      : []
    const snareOnsets = hasRealDrums
      ? filterSnareOnsetsAgainstKicks(rawSnareOnsets, kickOnsets, drumSpectral)
      : []
    const crashOnsets = hasRealDrums ? detectCrashOnsets(drumSpectral) : []

    // 3. 人声轨为主、伴奏轨补齐无人声区间的旋律起音与谱质心（先门控纯器乐串音）
    const vocalSpectral = extractSpectralFeatures(stems.vocals, sampleRate)
    const otherSpectral = extractSpectralFeatures(stems.other, sampleRate)
    const hasRealVocals = hasVocalPresence(vocalSpectral.rms, mixSpectral.rms)
    const vocalOnsets = hasRealVocals
      ? pickAdaptivePeaks(vocalSpectral.melodyFlux, vocalSpectral.sampleRate, vocalSpectral.hopSize, {
          windowSize: 16,
          localMultiplier: 1.6,
          globalMultiplier: 0.35,
          minIntervalSec: 0.12,
        })
      : []
    const otherOnsets = pickAdaptivePeaks(otherSpectral.melodyFlux, otherSpectral.sampleRate, otherSpectral.hopSize, {
      windowSize: 16,
      localMultiplier: 1.7,
      globalMultiplier: 0.4,
      minIntervalSec: 0.14,
    })
    const melodyOnsets = hasRealVocals
      ? mergeVocalAndOtherOnsets(vocalOnsets, otherOnsets, vocalSpectral)
      : otherOnsets
    const pitchCentroids = hasRealVocals
      ? blendPitchCentroids(vocalSpectral, otherSpectral)
      : otherSpectral.pitchCentroids
    const vocalNotes = hasRealVocals ? extractVocalNotes(stems.vocals, sampleRate) : []

    // 结合人声首句开口、快嘴连唱与真实鼓组连续入场，避免开唱即高潮或轻快主歌被误吞进纯前奏
    const introCueSec = resolveIntroCueSec(vocalNotes, kickOnsets, vocalOnsets)
    const segments = detectSegments(energyCurve, introCueSec)

    // 4. 贝斯轨：干净低频能量曲线 + 存在度门控贝斯起音（无鼓曲/清唱不误报串音）
    const lowEnergyCurve = computeEnergyCurve(stems.bass, sampleRate, 0.5)
    const hasRealBass = hasBassPresence(lowEnergyCurve, energyCurve)
    const bassOnsets = hasRealBass ? detectBassOnsets(stems.bass, sampleRate) : []

    // 5. 全频 Onsets、小数 BPM 与最优相位拍点（无鼓曲回退混音轨，避免在极弱串音上算拍速）
    const onsets = detectOnsetsFromSpectral(mixSpectral)
    const bpmSource = hasRealDrums ? stems.drums : mixMono
    const bpm = detectBPM(bpmSource, sampleRate, onsets, kickOnsets, snareOnsets)
    const beats = detectBeatsFromOnsets(mixMono, sampleRate, bpm, onsets, kickOnsets)

    return {
      version: '3.0',
      analysisEngine: 'demucs-onnx-v1',
      bpm,
      beats,
      onsets,
      energyCurve,
      segments,
      spectralFlux: [],
      duration,
      sampleRate,
      kickOnsets,
      snareOnsets,
      crashOnsets,
      bassOnsets,
      vocalOnsets,
      melodyOnsets,
      pitchCentroids,
      lowEnergyCurve,
      vocalNotes,
    }
  }

  detectBPM(
    samples: Float32Array,
    sampleRate: number,
    onsets?: number[],
    kickOnsets?: number[],
    snareOnsets?: number[],
  ): number {
    return detectBPM(samples, sampleRate, onsets, kickOnsets, snareOnsets)
  }

  computeEnergyCurve(samples: Float32Array, sampleRate: number, windowSec = 0.5): number[] {
    return computeEnergyCurve(samples, sampleRate, windowSec)
  }

  detectSegments(energyCurve: number[], introCueSec?: number): Segment[] {
    return detectSegments(energyCurve, introCueSec)
  }

  detectKickOnsets(samples: Float32Array, sampleRate: number): number[] {
    return detectKickOnsets(samples, sampleRate)
  }
}
