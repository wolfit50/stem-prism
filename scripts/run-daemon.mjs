/**
 * stem-prism 后台常驻守护启动脚本
 *
 * 用途：在 Windows 任务计划程序（用户交互会话）中静默启动 dist/index.js，
 *       负责单实例互斥、日志轮转（>10MB 自动归档）与 PID 文件维护。
 * 输入：无命令行参数，自动定位仓库根目录下的 dist/index.js 与 .env
 * 输出：stdout/stderr 持续写入 logs/stem-prism.log，存活 PID 写入 logs/stem-prism.pid
 * 依赖：仅使用 Node.js 内置模块
 */
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)
const repoRoot = path.resolve(__dirname, '..')
const entryFile = path.join(repoRoot, 'dist', 'index.js')
const logsDir = path.join(repoRoot, 'logs')
const logFile = path.join(logsDir, 'stem-prism.log')
const oldLogFile = path.join(logsDir, 'stem-prism.log.old')
const pidFile = path.join(logsDir, 'stem-prism.pid')
const MAX_LOG_BYTES = 10 * 1024 * 1024 // 10 MB

fs.mkdirSync(logsDir, { recursive: true })

// 体积超限时轮转旧日志，避免长期常驻占满磁盘
if (fs.existsSync(logFile) && fs.statSync(logFile).size >= MAX_LOG_BYTES) {
  try {
    fs.rmSync(oldLogFile, { force: true })
    fs.renameSync(logFile, oldLogFile)
  } catch {
    // 忽略被占用时的轮转异常，继续追加写入
  }
}

const logStream = fs.createWriteStream(logFile, { flags: 'a' })
const writeLine = (msg) => {
  logStream.write(`[${new Date().toISOString()}] ${msg}\n`)
}

function isProcessAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

// 防止重复拉起多个实例
if (fs.existsSync(pidFile)) {
  const existingPid = Number.parseInt(fs.readFileSync(pidFile, 'utf8').trim(), 10)
  if (isProcessAlive(existingPid)) {
    writeLine(`[daemon] stem-prism 已在运行 (PID=${existingPid})，跳过重复启动`)
    logStream.end()
    process.exit(0)
  }
}

if (!fs.existsSync(entryFile)) {
  writeLine(`[daemon] ERROR: 未找到编译产物 ${entryFile}，请先执行 pnpm build`)
  logStream.end()
  process.exit(1)
}

writeLine(`[daemon] 正在启动 stem-prism (${entryFile})`)

const child = spawn(process.execPath, [entryFile], {
  cwd: repoRoot,
  stdio: ['ignore', 'pipe', 'pipe'],
  windowsHide: true,
  env: process.env,
})

if (child.pid) {
  fs.writeFileSync(pidFile, String(child.pid), 'utf8')
}

child.stdout?.pipe(logStream, { end: false })
child.stderr?.pipe(logStream, { end: false })

const cleanupPid = () => {
  try {
    if (fs.existsSync(pidFile)) {
      const recorded = Number.parseInt(fs.readFileSync(pidFile, 'utf8').trim(), 10)
      if (recorded === child.pid) fs.rmSync(pidFile, { force: true })
    }
  } catch {
    // 忽略清理异常
  }
}

const forwardStop = (signal) => {
  writeLine(`[daemon] 收到停止信号 ${signal}，正在关闭子进程 (PID=${child.pid ?? 'unknown'})`)
  try {
    child.kill('SIGTERM')
  } catch {
    // 忽略已退出子进程
  }
}

process.on('SIGINT', () => forwardStop('SIGINT'))
process.on('SIGTERM', () => forwardStop('SIGTERM'))

child.on('error', (err) => {
  writeLine(`[daemon] 启动子进程失败: ${err.message}`)
  cleanupPid()
  logStream.end(() => process.exit(1))
})

child.on('exit', (code, signal) => {
  writeLine(`[daemon] stem-prism 已退出 (code=${code ?? 'null'}, signal=${signal ?? 'none'})`)
  cleanupPid()
  logStream.end(() => process.exit(code ?? 0))
})
