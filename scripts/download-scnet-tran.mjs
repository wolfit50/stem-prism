#!/usr/bin/env node
/**
 * 下载并校验 SCNet Tran ONNX 模型（scnet-tran-core-2.75s-v1.onnx，约 45MB，opset 17，fp32）
 * 用法：pnpm model:download:scnet-tran
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { pipeline } from 'node:stream/promises'
import { Readable } from 'node:stream'

const MODEL_URL =
  process.env.SCNET_TRAN_DOWNLOAD_URL?.trim() ||
  'https://huggingface.co/t4t2k1m/yt-precount-scnet-tran-onnx/resolve/main/scnet-tran-core-2.75s-v1.onnx'
const EXPECTED_SHA256 = 'e2c6e2807e1deb937150c2c2d21db57b597388a67460706242e6f23a2d8f9c56'
const TARGET_PATH = path.resolve(
  process.env.SCNET_TRAN_MODEL_PATH?.trim() || './models/scnet-tran-core-2.75s-v1.onnx',
)

async function sha256File(filePath) {
  const hash = crypto.createHash('sha256')
  for await (const chunk of fs.createReadStream(filePath)) {
    hash.update(chunk)
  }
  return hash.digest('hex')
}

async function main() {
  if (fs.existsSync(TARGET_PATH)) {
    const existing = await sha256File(TARGET_PATH)
    if (existing === EXPECTED_SHA256) {
      console.log(`Already present and verified: ${TARGET_PATH}`)
      return
    }
    console.warn(`Existing file checksum mismatch (${existing}), re-downloading...`)
  }

  fs.mkdirSync(path.dirname(TARGET_PATH), { recursive: true })
  const tmpPath = `${TARGET_PATH}.tmp`

  console.log(`Downloading ${MODEL_URL} -> ${TARGET_PATH}`)
  const res = await fetch(MODEL_URL, { redirect: 'follow' })
  if (!res.ok || !res.body) {
    throw new Error(`Download failed: HTTP ${res.status} ${res.statusText}`)
  }

  try {
    await pipeline(Readable.fromWeb(res.body), fs.createWriteStream(tmpPath))

    const actual = await sha256File(tmpPath)
    if (actual !== EXPECTED_SHA256) {
      throw new Error(`SHA-256 mismatch! expected=${EXPECTED_SHA256} actual=${actual}`)
    }

    fs.renameSync(tmpPath, TARGET_PATH)
    const sizeMb = (fs.statSync(TARGET_PATH).size / (1024 * 1024)).toFixed(2)
    console.log(`Verified (${sizeMb} MB, SHA-256 OK): ${TARGET_PATH}`)
  } catch (err) {
    fs.rmSync(tmpPath, { force: true })
    throw err
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err))
  process.exit(1)
})
