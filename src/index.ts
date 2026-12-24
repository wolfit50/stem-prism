import 'dotenv/config'
import { createApp } from './app.js'

const host = process.env.HOST || '0.0.0.0'
const port = Number(process.env.PORT || 3100)

const { app, separator } = createApp()

let shuttingDown = false
const shutdown = async (signal: string) => {
  if (shuttingDown) return
  shuttingDown = true
  app.log.info(`Received ${signal}, releasing ONNX session and shutting down...`)
  try {
    await separator.release()
    await app.close()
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
