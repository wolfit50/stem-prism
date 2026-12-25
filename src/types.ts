export type SegmentType = 'intro' | 'verse' | 'pre_chorus' | 'chorus' | 'bridge' | 'outro'

export interface Segment {
  type: SegmentType
  startTime: number
  endTime: number
}

export interface VocalNote {
  /** 人声延音起音时刻（秒） */
  time: number
  /** 连续稳定发声持续时长（秒） */
  duration: number
  /** 归一化人声对数基频（0~1，对应 85Hz~1000Hz） */
  pitch: number
}

/**
 * 与 Beat Journey (@beat-journey/shared) 严格对齐的音频分析结果契约
 */
export interface AnalysisResult {
  version?: string
  analysisEngine?: 'dsp-v3' | 'demucs-onnx-v1'
  bpm: number
  beats: number[]
  onsets: number[]
  energyCurve: number[]
  segments: Segment[]
  spectralFlux: number[]
  duration: number
  sampleRate: number
  kickOnsets?: number[]
  snareOnsets?: number[]
  melodyOnsets?: number[]
  pitchCentroids?: number[]
  lowEnergyCurve?: number[]
  vocalNotes?: VocalNote[]
}

export interface StereoPCM {
  left: Float32Array
  right: Float32Array
  sampleRate: number
}

export interface MonoStems {
  drums: Float32Array
  bass: Float32Array
  other: Float32Array
  vocals: Float32Array
  sampleRate: number
}

export type ExecutionProviderChoice = 'auto' | 'webgpu' | 'dml' | 'cuda' | 'coreml' | 'cpu'
