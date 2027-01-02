#!/usr/bin/env node
/**
 * 统一模型下载与 SHA-256 校验脚本
 * 用法：
 *   pnpm model:download              # 下载并校验全部模型（默认 all）
 *   pnpm model:download htdemucs     # 仅下载 HTDemucs（约 354 MB）
 *   pnpm model:download basic-pitch  # 仅下载 Basic Pitch（约 225 KB）
 *   pnpm model:download scnet-tran   # 仅下载 SCNet Tran（约 45 MB）
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { pipeline } from 'node:stream/promises'
import { Readable } from 'node:stream'

const MODELS = {
  htdemucs: {
    url:
      process.env.DEMUCS_DOWNLOAD_URL?.trim() ||
      'https://huggingface.co/ferrite-stems/htdemucs-onnx-dml/resolve/main/htdemucs-dml.onnx',
    targetPath: path.resolve(process.env.DEMUCS_MODEL_PATH?.trim() || './models/htdemucs-dml.onnx'),
    sha256: '9e06fef2b23e0f772c6a0cedc4da3aeacb066fa2fa7b6bf70ba08bb1db6220ab',
  },
  'basic-pitch': {
    url:
      process.env.BASIC_PITCH_DOWNLOAD_URL?.trim() ||
      'https://raw.githubusercontent.com/spotify/basic-pitch/main/basic_pitch/saved_models/icassp_2022/nmp.onnx',
    targetPath: path.resolve(process.env.BASIC_PITCH_MODEL_PATH?.trim() || './models/basic-pitch.onnx'),
    sha256: '2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec',
  },
  'scnet-tran': {
    url:
      process.env.SCNET_TRAN_DOWNLOAD_URL?.trim() ||
      'https://huggingface.co/t4t2k1m/yt-precount-scnet-tran-onnx/resolve/main/scnet-tran-core-2.75s-v1.onnx',
    targetPath: path.resolve(
      process.env.SCNET_TRAN_MODEL_PATH?.trim() || './models/scnet-tran-core-2.75s-v1.onnx',
    ),
    sha256: 'e2c6e2807e1deb937150c2c2d21db57b597388a67460706242e6f23a2d8f9c56',
  },
}

/** 计算本地文件 SHA-256 摘要（流式读取，避免大文件占满内存） */
async function sha256File(filePath) {
  const hash = crypto.createHash('sha256')
  for await (const chunk of fs.createReadStream(filePath)) {
    hash.update(chunk)
  }
  return hash.digest('hex')
}

/** 下载单个模型并执行原子落盘 + SHA-256 校验 */
async function downloadModel(name) {
  const { url, targetPath, sha256 } = MODELS[name]

  if (fs.existsSync(targetPath)) {
    const existing = await sha256File(targetPath)
    if (existing === sha256) {
      console.log(`[${name}] Already present and verified: ${targetPath}`)
      return
    }
    console.warn(`[${name}] Existing file checksum mismatch (${existing}), re-downloading...`)
  }

  fs.mkdirSync(path.dirname(targetPath), { recursive: true })
  const tmpPath = `${targetPath}.tmp`

  console.log(`[${name}] Downloading ${url} -> ${targetPath}`)
  const res = await fetch(url, { redirect: 'follow' })
  if (!res.ok || !res.body) {
    throw new Error(`[${name}] Download failed: HTTP ${res.status} ${res.statusText}`)
  }

  try {
    await pipeline(Readable.fromWeb(res.body), fs.createWriteStream(tmpPath))

    const actual = await sha256File(tmpPath)
    if (actual !== sha256) {
      throw new Error(`[${name}] SHA-256 mismatch! expected=${sha256} actual=${actual}`)
    }

    fs.renameSync(tmpPath, targetPath)
    const sizeMb = (fs.statSync(targetPath).size / (1024 * 1024)).toFixed(2)
    console.log(`[${name}] Verified (${sizeMb} MB, SHA-256 OK): ${targetPath}`)
  } catch (err) {
    fs.rmSync(tmpPath, { force: true })
    throw err
  }
}

async function main() {
  const arg = (process.argv[2] || 'all').trim().toLowerCase()
  const targets = arg === 'all' ? Object.keys(MODELS) : Object.hasOwn(MODELS, arg) ? [arg] : null

  if (!targets) {
    console.error(`Unknown model: "${arg}". Expected one of: ${Object.keys(MODELS).join(' | ')} | all`)
    process.exit(1)
  }

  for (const name of targets) {
    await downloadModel(name)
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err))
  process.exit(1)
})
