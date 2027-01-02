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

export interface OtherNote {
  /** 乐器音符起音时刻（秒） */
  time: number
  /** 乐器音符持续时长（秒） */
  duration: number
  /** MIDI 音高编号（40~96，对应 E2~C7） */
  midi: number
  /** 置信度 / 相对力度（0~1） */
  velocity: number
  /** 同拍是否伴随有效和弦音（距主音 >= 3 半音且置信度达标） */
  chord?: boolean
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
  /** @deprecated 恒为空数组，保留字段以兼容旧缓存与响应 */
  spectralFlux?: number[]
  duration: number
  sampleRate: number
  kickOnsets?: number[]
  snareOnsets?: number[]
  crashOnsets?: number[]
  bassOnsets?: number[]
  vocalOnsets?: number[]
  melodyOnsets?: number[]
  pitchCentroids?: number[]
  lowEnergyCurve?: number[]
  vocalNotes?: VocalNote[]
  otherNotes?: OtherNote[]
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

export type StemModelId = 'htdemucs' | 'scnet-tran'

export interface StemSeparatorStatus {
  id: StemModelId
  model: string
  modelPath: string
  modelReady: boolean
  provider: string
  providers: string[]
  sessionLoaded: boolean
  overlap: number
  idleReleaseMs: number
  fallbackReason?: string
}

export interface IStemSeparator {
  getStatus(): StemSeparatorStatus
  separateToMonoStems(
    stereo: StereoPCM,
    onProgress?: (ratio: number) => void,
  ): Promise<MonoStems>
  release(): Promise<void>
}
