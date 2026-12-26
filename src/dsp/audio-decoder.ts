import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type { StereoPCM } from '../types.js'

/**
 * 底层音频解码模块（基于 FFmpeg 将任意格式音频解码为 44.1kHz 立体声 Planar Float32 PCM）
 * - 输入：音频文件路径、目标采样率与 FFmpeg 可执行路径
 * - 输出：StereoPCM（左右声道独立 Float32Array）及立体声转单声道辅助函数
 * - 依赖：Node child_process / fs / os / path 与外部 ffmpeg 命令
 */

const DECODE_TIMEOUT_MS = 2 * 60_000

/**
 * 用 FFmpeg 将原始音频文件解码为立体声 Planar Float32 PCM（默认 44.1kHz）
 */
export async function decodeToStereoPCM(
  filePath: string,
  sampleRate = 44100,
  ffmpegBin = process.env.FFMPEG_PATH?.trim() || 'ffmpeg',
): Promise<StereoPCM> {
  const tmpOut = path.join(os.tmpdir(), `sp-pcm-${Date.now()}-${Math.random().toString(36).slice(2)}.f32le`)
  try {
    await new Promise<void>((resolve, reject) => {
      const proc = spawn(
        ffmpegBin,
        ['-y', '-i', filePath, '-acodec', 'pcm_f32le', '-ar', String(sampleRate), '-ac', '2', '-f', 'f32le', tmpOut],
        { stdio: ['ignore', 'ignore', 'pipe'] },
      )
      let stderr = ''
      let timedOut = false
      const timer = setTimeout(() => {
        timedOut = true
        proc.kill('SIGKILL')
      }, DECODE_TIMEOUT_MS)

      proc.stderr?.on('data', (chunk: Buffer) => {
        if (stderr.length < 4096) stderr += chunk.toString('utf8')
      })
      proc.on('error', (err) => {
        clearTimeout(timer)
        reject(err)
      })
      proc.on('close', (code) => {
        clearTimeout(timer)
        if (timedOut) {
          reject(new Error(`ffmpeg decode timed out after ${DECODE_TIMEOUT_MS / 1000}s`))
        } else if (code === 0) {
          resolve()
        } else {
          reject(new Error(`ffmpeg exited with code ${code}: ${stderr.trim().slice(-300)}`))
        }
      })
    })

    const raw = await fs.promises.readFile(tmpOut)
    const interleaved = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4)
    const frameCount = interleaved.length >> 1
    const left = new Float32Array(frameCount)
    const right = new Float32Array(frameCount)
    for (let i = 0; i < frameCount; i++) {
      left[i] = interleaved[i << 1]
      right[i] = interleaved[(i << 1) | 1]
    }
    return { left, right, sampleRate }
  } finally {
    fs.rm(tmpOut, { force: true }, () => {})
  }
}

/**
 * 将立体声 Planar PCM 均权下混为单声道 Float32 PCM
 */
export function mixStereoToMono(stereo: StereoPCM): Float32Array {
  const len = Math.min(stereo.left.length, stereo.right.length)
  const mono = new Float32Array(len)
  for (let i = 0; i < len; i++) {
    mono[i] = (stereo.left[i] + stereo.right[i]) * 0.5
  }
  return mono
}
