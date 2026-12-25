/**
 * stem-prism Windows 任务计划程序一体化运维脚本
 *
 * 用途：以「用户交互会话（Session 1）静默自启」方式注册/管理 stem-prism 后台常驻任务，
 *       既无命令行黑框，又完整保留 RX 5700 等独显的 WebGPU / DX12 访问能力。
 * 用法：node scripts/service-task.mjs <install|uninstall|start|stop|restart|status|logs>
 * 依赖：仅使用 Node.js 内置模块与 Windows 原生 PowerShell ScheduledTasks 模块
 */
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)
const repoRoot = path.resolve(__dirname, '..')
const vbsPath = path.join(__dirname, 'start-hidden.vbs')
const distEntry = path.join(repoRoot, 'dist', 'index.js')
const logsDir = path.join(repoRoot, 'logs')
const logFile = path.join(logsDir, 'stem-prism.log')
const pidFile = path.join(logsDir, 'stem-prism.pid')

const TASK_NAME = 'StemPrismWorker'

if (process.platform !== 'win32') {
  console.error('该脚本仅用于 Windows 任务计划程序管理（Linux 请使用 systemd，macOS 请使用 launchd）。')
  process.exit(1)
}

/** 从 .env 读取监听端口与可选鉴权 Token，用于健康探活 */
function readEnvConfig() {
  const envPath = path.join(repoRoot, '.env')
  let port = 3100
  let token = ''
  if (fs.existsSync(envPath)) {
    const lines = fs.readFileSync(envPath, 'utf8').split(/\r?\n/)
    for (const raw of lines) {
      const line = raw.trim()
      if (!line || line.startsWith('#')) continue
      const eq = line.indexOf('=')
      if (eq < 0) continue
      const key = line.slice(0, eq).trim()
      const val = line.slice(eq + 1).trim()
      if (key === 'PORT' && Number(val) > 0) port = Number(val)
      if (key === 'WORKER_TOKEN') token = val
    }
  }
  return { port, token }
}

/** 通过 UTF-16LE Base64 -EncodedCommand 执行 PowerShell，避免中文路径与引号转义问题 */
function runPs(script) {
  const fullScript = `$ProgressPreference = 'SilentlyContinue'\n${script}`
  const encoded = Buffer.from(fullScript, 'utf16le').toString('base64')
  return execFileSync(
    'powershell.exe',
    ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', encoded],
    { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] },
  ).trim()
}

function escapePsSingle(str) {
  return str.replace(/'/g, "''")
}

function readRecordedPid() {
  if (!fs.existsSync(pidFile)) return null
  const pid = Number.parseInt(fs.readFileSync(pidFile, 'utf8').trim(), 10)
  return Number.isInteger(pid) && pid > 0 ? pid : null
}

function isPidAlive(pid) {
  if (!pid) return false
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

async function fetchHealth(timeoutMs = 2000) {
  const { port, token } = readEnvConfig()
  const headers = token ? { 'X-Worker-Token': token } : {}
  try {
    const res = await fetch(`http://127.0.0.1:${port}/health`, {
      headers,
      signal: AbortSignal.timeout(timeoutMs),
    })
    if (!res.ok) return { ok: false, status: res.status }
    return await res.json()
  } catch {
    return null
  }
}

async function waitForHealth(maxWaitMs = 8000) {
  const deadline = Date.now() + maxWaitMs
  while (Date.now() < deadline) {
    const health = await fetchHealth(1000)
    if (health?.ok) return health
    await new Promise((r) => setTimeout(r, 400))
  }
  return null
}

function stopRunningInstance() {
  // 1. 先尝试停止计划任务（会结束 wscript 包装器）
  try {
    runPs(`
      $t = Get-ScheduledTask -TaskName '${TASK_NAME}' -ErrorAction SilentlyContinue
      if ($t -and $t.State -eq 'Running') { Stop-ScheduledTask -TaskName '${TASK_NAME}' }
    `)
  } catch {
    // 任务未注册或已停止时忽略
  }

  // 2. 精准结束当前仓库启动的 node.exe 进程（先查 PID 文件，再按命令行校验防残留）
  const pid = readRecordedPid()
  if (pid && isPidAlive(pid)) {
    try {
      process.kill(pid, 'SIGTERM')
    } catch {
      // 忽略已退出
    }
  }

  const normalizedEntry = escapePsSingle(distEntry.toLowerCase())
  const normalizedDaemon = escapePsSingle(path.join(__dirname, 'run-daemon.mjs').toLowerCase())
  try {
    runPs(`
      Get-CimInstance Win32_Process -Filter "Name='node.exe'" | Where-Object {
        $cmd = ($_.CommandLine + '').ToLower()
        $cmd.Contains('${normalizedEntry}') -or $cmd.Contains('${normalizedDaemon}')
      } | ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
      }
    `)
  } catch {
    // 忽略无匹配进程
  }

  if (fs.existsSync(pidFile)) {
    try {
      fs.rmSync(pidFile, { force: true })
    } catch {
      // 忽略清理异常
    }
  }
}

async function cmdInstall() {
  if (!fs.existsSync(distEntry)) {
    console.error(`未找到编译产物 ${distEntry}，请先运行 pnpm build`)
    process.exit(1)
  }

  stopRunningInstance()

  const vbsEscaped = escapePsSingle(vbsPath)
  const rootEscaped = escapePsSingle(repoRoot)
  const ps = `
    $user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $action = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument '//B //Nologo "${vbsEscaped}"' -WorkingDirectory '${rootEscaped}'
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet \`
      -AllowStartIfOnBatteries \`
      -DontStopIfGoingOnBatteries \`
      -ExecutionTimeLimit ([TimeSpan]::Zero) \`
      -MultipleInstances IgnoreNew \`
      -RestartCount 3 \`
      -RestartInterval (New-TimeSpan -Minutes 1) \`
      -StartWhenAvailable
    Register-ScheduledTask -TaskName '${TASK_NAME}' -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description 'Stem Prism HTDemucs ONNX 4-stem audio worker (Interactive session for WebGPU)' -Force | Out-Null
    Start-ScheduledTask -TaskName '${TASK_NAME}'
    Write-Output "REGISTERED:$user"
  `

  const out = runPs(ps)
  console.log(`已注册并启动计划任务 ${TASK_NAME}（${out.replace('REGISTERED:', '')}，登录自动静默运行）`)

  const health = await waitForHealth(8000)
  if (health) {
    console.log(
      `服务就绪：provider=${health.provider}, model=${health.model}, modelReady=${health.modelReady}, PID=${readRecordedPid() ?? 'unknown'}`,
    )
  } else {
    console.error(`服务未在 8 秒内响应 /health，请执行 pnpm service:logs 查看日志：${logFile}`)
    process.exit(1)
  }
}

async function cmdStart() {
  if (!fs.existsSync(distEntry)) {
    console.error(`未找到编译产物 ${distEntry}，请先运行 pnpm build`)
    process.exit(1)
  }
  runPs(`Start-ScheduledTask -TaskName '${TASK_NAME}'`)
  const health = await waitForHealth(8000)
  if (health) {
    console.log(`已启动 ${TASK_NAME}：provider=${health.provider}, PID=${readRecordedPid() ?? 'unknown'}`)
  } else {
    console.error(`启动后未响应 /health，请检查日志：${logFile}`)
    process.exit(1)
  }
}

function cmdStop() {
  stopRunningInstance()
  console.log(`已停止 ${TASK_NAME} 后台服务`)
}

async function cmdRestart() {
  stopRunningInstance()
  await new Promise((r) => setTimeout(r, 400))
  await cmdStart()
}

function cmdUninstall() {
  stopRunningInstance()
  runPs(`
    $t = Get-ScheduledTask -TaskName '${TASK_NAME}' -ErrorAction SilentlyContinue
    if ($t) { Unregister-ScheduledTask -TaskName '${TASK_NAME}' -Confirm:$false }
  `)
  console.log(`已停止服务并注销计划任务 ${TASK_NAME}`)
}

async function cmdStatus() {
  let taskState = '未注册'
  try {
    taskState = runPs(`
      $t = Get-ScheduledTask -TaskName '${TASK_NAME}' -ErrorAction SilentlyContinue
      if ($t) { $t.State.ToString() } else { '未注册' }
    `)
  } catch {
    taskState = '查询失败'
  }

  const pid = readRecordedPid()
  const alive = isPidAlive(pid)
  const health = await fetchHealth(2000)

  console.log(`计划任务 [${TASK_NAME}] 状态：${taskState}`)
  console.log(`后台进程 PID：${pid ?? '无'}（${alive ? '运行中' : '未运行'}）`)
  console.log(`日志文件：${logFile}`)
  if (health) {
    console.log(`健康探活：ONLINE -> ${JSON.stringify(health)}`)
  } else {
    console.log('健康探活：OFFLINE')
  }
}

function cmdLogs() {
  if (!fs.existsSync(logFile)) {
    console.log(`暂无日志文件：${logFile}`)
    return
  }
  const lines = fs.readFileSync(logFile, 'utf8').split(/\r?\n/)
  const tail = lines.slice(-45).join('\n')
  console.log(tail)
}

const action = (process.argv[2] || 'status').toLowerCase()
switch (action) {
  case 'install':
    await cmdInstall()
    break
  case 'uninstall':
    cmdUninstall()
    break
  case 'start':
    await cmdStart()
    break
  case 'stop':
    cmdStop()
    break
  case 'restart':
    await cmdRestart()
    break
  case 'status':
    await cmdStatus()
    break
  case 'logs':
    cmdLogs()
    break
  default:
    console.error('用法：node scripts/service-task.mjs <install|uninstall|start|stop|restart|status|logs>')
    process.exit(1)
}
