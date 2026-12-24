export type SegmentType = 'intro' | 'verse' | 'pre_chorus' | 'chorus' | 'bridge' | 'outro'

export interface Segment {
  type: SegmentType
  startTime: number
  endTime: number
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

export type ExecutionProviderChoice = 'auto' | 'dml' | 'cuda' | 'coreml' | 'cpu'
