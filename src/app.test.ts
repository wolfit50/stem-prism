import { describe, it, expect, afterEach, vi } from 'vitest'
import type { FastifyInstance } from 'fastify'
import { createApp } from './app.js'
import { ScnetTranSeparator } from './services/scnet-tran-separator.js'
import { StemSeparator } from './services/stem-separator.js'

function buildMultipartAudio(
  filename = 'test.mp3',
  content = Buffer.from('fake-audio-bytes'),
  fields: Record<string, string> = {},
) {
  const boundary = '----StemPrismTestBoundary'
  const chunks: Buffer[] = []
  for (const [name, value] of Object.entries(fields)) {
    chunks.push(
      Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="${name}"\r\n\r\n${value}\r\n`),
    )
  }
  chunks.push(
    Buffer.from(
      `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${filename}"\r\nContent-Type: audio/mpeg\r\n\r\n`,
    ),
    content,
    Buffer.from(`\r\n--${boundary}--\r\n`),
  )
  return {
    boundary,
    payload: Buffer.concat(chunks),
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

  it('GET /health 返回服务与双模型状态', async () => {
    const separator = new StemSeparator({
      modelPath: './models/non-existent.onnx',
      provider: 'cpu',
    })
    const scnet = new ScnetTranSeparator({
      modelPath: './models/non-existent-scnet.onnx',
      provider: 'cpu',
    })
    ;({ app } = createApp({ separators: { htdemucs: separator, 'scnet-tran': scnet } }))
    const res = await app.inject({ method: 'GET', url: '/health' })
    expect(res.statusCode).toBe(200)
    const body = res.json()
    expect(body.engine).toBe('demucs-onnx-v1')
    expect(body.activeModel).toBe('htdemucs')
    expect(body.defaultModel).toBe('htdemucs')
    expect(body.modelReady).toBe(false)
    expect(body.provider).toBe('cpu')
    expect(body.availableModels.htdemucs.ready).toBe(false)
    expect(body.availableModels['scnet-tran'].ready).toBe(false)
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

  it('POST /analyze 支持按请求切换 model 并在切换前释放旧分离器会话，未知模型返回 400', async () => {
    const htdemucs = new StemSeparator({ modelPath: './models/missing.onnx', provider: 'cpu' })
    const scnet = new ScnetTranSeparator({ modelPath: './models/missing-scnet.onnx', provider: 'cpu' })
    const htReleaseSpy = vi.spyOn(htdemucs, 'release')
    const seenModels: string[] = []

    ;({ app } = createApp({
      separators: { htdemucs, 'scnet-tran': scnet },
      defaultModel: 'htdemucs',
      analyzeFileOverride: async (_filePath, model) => {
        seenModels.push(model)
        return {
          bpm: 120,
          beats: [],
          onsets: [],
          energyCurve: [],
          segments: [],
          spectralFlux: [],
          duration: 5,
          sampleRate: 44100,
        }
      },
    }))

    // 非法 model 参数 -> 400
    const badReq = buildMultipartAudio('a.mp3', Buffer.from('abc'), { model: 'invalid-model' })
    const badRes = await app.inject({
      method: 'POST',
      url: '/analyze',
      headers: { 'content-type': `multipart/form-data; boundary=${badReq.boundary}` },
      payload: badReq.payload,
    })
    expect(badRes.statusCode).toBe(400)

    // 切换到 scnet-tran -> 先 release 旧的 htdemucs 再执行
    const okReq = buildMultipartAudio('a.mp3', Buffer.from('abc'), { model: 'scnet-tran' })
    const okRes = await app.inject({
      method: 'POST',
      url: '/analyze',
      headers: { 'content-type': `multipart/form-data; boundary=${okReq.boundary}` },
      payload: okReq.payload,
    })
    expect(okRes.statusCode).toBe(200)
    expect(seenModels).toEqual(['scnet-tran'])
    expect(htReleaseSpy).toHaveBeenCalledTimes(1)

    const health = await app.inject({ method: 'GET', url: '/health' })
    expect(health.json().activeModel).toBe('scnet-tran')
  })

  it('POST /analyze?model=scnet-tran 在默认 htdemucs 就绪但目标 scnet-tran 缺失时返回 503', async () => {
    const htdemucs = new StemSeparator({
      provider: 'cpu',
      customRunner: async (_input, len) => new Float32Array(4 * 2 * len),
    })
    const scnet = new ScnetTranSeparator({
      modelPath: './models/missing-scnet.onnx',
      provider: 'cpu',
    })
    ;({ app } = createApp({ separators: { htdemucs, 'scnet-tran': scnet }, defaultModel: 'htdemucs' }))

    const { boundary, payload } = buildMultipartAudio()
    const res = await app.inject({
      method: 'POST',
      url: '/analyze?model=scnet-tran',
      headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
      payload,
    })
    expect(res.statusCode).toBe(503)
    expect(res.json().error).toContain('scnet-tran')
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
