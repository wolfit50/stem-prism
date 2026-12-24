import { describe, it, expect, afterEach, vi } from 'vitest'
import type { FastifyInstance } from 'fastify'
import { createApp } from './app.js'
import { StemSeparator } from './services/stem-separator.js'

function buildMultipartAudio(filename = 'test.mp3', content = Buffer.from('fake-audio-bytes')) {
  const boundary = '----StemPrismTestBoundary'
  const head = Buffer.from(
    `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${filename}"\r\nContent-Type: audio/mpeg\r\n\r\n`,
  )
  const tail = Buffer.from(`\r\n--${boundary}--\r\n`)
  return {
    boundary,
    payload: Buffer.concat([head, content, tail]),
  }
}

describe('stem-prism HTTP API', () => {
  let app: FastifyInstance | null = null

  afterEach(async () => {
    if (app) {
      await app.close()
      app = null
    }
  })

  it('GET /health 返回服务与模型状态', async () => {
    const separator = new StemSeparator({
      modelPath: './models/non-existent.onnx',
      provider: 'cpu',
    })
    ;({ app } = createApp({ separator }))
    const res = await app.inject({ method: 'GET', url: '/health' })
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.engine).toBe('demucs-onnx-v1')
    expect(body.modelReady).toBe(false)
    expect(body.provider).toBe('cpu')
  })

  it('POST /analyze 在配置 WORKER_TOKEN 时拒绝未授权请求并返回 401', async () => {
    ;({ app } = createApp({
      workerToken: 'secret-token',
      analyzeFileOverride: async () => ({
        bpm: 128,
        beats: [],
        onsets: [],
        energyCurve: [],
        segments: [],
        spectralFlux: [],
        duration: 10,
        sampleRate: 44100,
      }),
    }))

    const { boundary, payload } = buildMultipartAudio()
    const unauth = await app.inject({
      method: 'POST',
      url: '/analyze',
      headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
      payload,
    })
    expect(unauth.statusCode).toBe(401)

    const authed = await app.inject({
      method: 'POST',
      url: '/analyze',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-worker-token': 'secret-token',
      },
      payload,
    })
    expect(authed.statusCode).toBe(200)
    expect(authed.json().bpm).toBe(128)
  })

  it('POST /analyze 拒绝非 multipart 请求并返回 400', async () => {
    ;({ app } = createApp())
    const res = await app.inject({
      method: 'POST',
      url: '/analyze',
      headers: { 'content-type': 'application/json' },
      payload: JSON.stringify({ hello: 'world' }),
    })
    expect(res.statusCode).toBe(400)
  })

  it('POST /analyze 在上传文件超过大小限制被截断时返回 413 且不进入分析', async () => {
    const analyzeSpy = vi.fn()
    ;({ app } = createApp({
      maxUploadMb: 0.001, // ~1KB 限制
      analyzeFileOverride: analyzeSpy,
    }))

    const { boundary, payload } = buildMultipartAudio('oversized.flac', Buffer.alloc(4096, 0x41))
    const res = await app.inject({
      method: 'POST',
      url: '/analyze',
      headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
      payload,
    })
    expect(res.statusCode).toBe(413)
    expect(analyzeSpy).not.toHaveBeenCalled()
  })

  it('POST /analyze 在模型缺失时返回 503 以便 Beat Journey 自动降级', async () => {
    const separator = new StemSeparator({ modelPath: './models/missing.onnx', provider: 'cpu' })
    ;({ app } = createApp({ separator }))

    const { boundary, payload } = buildMultipartAudio()
    const res = await app.inject({
      method: 'POST',
      url: '/analyze',
      headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
      payload,
    })
    expect(res.statusCode).toBe(503)
  })

  it('GET /health 在配置 WORKER_TOKEN 时准确返回 authRequired 与 authOk 状态', async () => {
    const separator = new StemSeparator({ modelPath: './models/non-existent.onnx', provider: 'cpu' })
    ;({ app } = createApp({ separator, workerToken: 'my-secret' }))

    const wrong = await app.inject({
      method: 'GET',
      url: '/health',
      headers: { 'x-worker-token': 'wrong' },
    })
    expect(wrong.statusCode).toBe(200)
    expect(wrong.json()).toMatchObject({ authRequired: true, authOk: false })

    const right = await app.inject({
      method: 'GET',
      url: '/health',
      headers: { 'x-worker-token': 'my-secret' },
    })
    expect(right.statusCode).toBe(200)
    expect(right.json()).toMatchObject({ authRequired: true, authOk: true })
  })
})
