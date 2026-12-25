import 'dotenv/config'
import { createApp } from './app.js'

const host = process.env.HOST?.trim() || '0.0.0.0'
const rawPort = process.env.PORT?.trim()
const port = rawPort && Number.isFinite(Number(rawPort)) ? Number(rawPort) : 3100

const { app, separator, basicPitch } = createApp()

let shuttingDown = false
const shutdown = async (signal: string) => {
  if (shuttingDown) return
  shuttingDown = true
  app.log.info(`Received ${signal}, closing HTTP server and releasing ONNX sessions...`)
  try {
    await app.close()
    await separator.release()
    await basicPitch.release()
  } finally {
    process.exit(0)
  }
}

process.on('SIGINT', () => void shutdown('SIGINT'))
process.on('SIGTERM', () => void shutdown('SIGTERM'))

app.listen({ host, port }).catch((err) => {
  app.log.error(err)
  process.exit(1)
})
