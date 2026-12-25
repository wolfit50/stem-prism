# stem-prism

独立、零 Python 依赖的 **HTDemucs ONNX 4 分轨音频分析服务**，作为 [Beat Journey](https://github.com/wolfit50/best-journey) 的可选外部算力节点（支持 Windows DirectML 独显、Linux/macOS 多核 CPU 与 CoreML）。

上传原始音频文件（MP3 / M4A / FLAC / WAV），本地通过 FFmpeg 解码 + `onnxruntime-node` 滑窗 4 分轨（`drums / bass / other / vocals`）+ 多频段 FFT 特征提取，仅返回几十 KB 的标准 `AnalysisResult` JSON，**零分轨音频落盘**。

## 快速开始

### 1. 准备环境
- Node.js `>= 22.12.0`
- 系统 `PATH` 中可用的 `ffmpeg`（或通过 `.env` 的 `FFMPEG_PATH` 指定）
- 准备单文件 4 轨 HTDemucs ONNX 模型并放入 `models/htdemucs-dml.onnx`（模型不进 Git）：
  - Windows WebGPU / DirectML（AMD / NVIDIA / Intel）推荐：`ferrite-stems/htdemucs-onnx-dml`
  - 跨平台通用：`StemSplitio/htdemucs-onnx`（标准 316 MB 或 fp16 权重版 166 MB）
- **可选增强（强烈推荐）**：下载 Spotify Basic Pitch 官方轻量 ONNX 模型（仅 225 KB，Apache-2.0，[spotify/basic-pitch `nmp.onnx`](https://github.com/spotify/basic-pitch/blob/main/basic_pitch/saved_models/icassp_2022/nmp.onnx)）并放至 `models/basic-pitch.onnx`，自动对 `other` 轨进行 88 键复音 MIDI 转录，输出 `otherNotes` 供 4K / 跑酷 / 冲刺使用（缺失时静默跳过）。

### 2. 安装与启动

```bash
pnpm install
cp .env.example .env
pnpm dev
```

生产模式：

```bash
pnpm build
pnpm start
```

### 3. Windows 后台常驻服务（推荐：任务计划程序）

Windows 下建议使用系统自带任务计划程序在**用户交互会话（Session 1）**中静默常驻，既无命令行黑框，又避免 Windows 系统服务 Session 0 隔离导致 WebGPU / DX12 独显不可用：

```bash
pnpm build
pnpm service:install   # 注册开机登录自动静默运行并立即启动（任务名 StemPrismWorker）
pnpm service:status    # 查看任务状态、PID 与 /health 探活
pnpm service:logs      # 查看最近运行日志（logs/stem-prism.log，>10MB 自动轮转）
pnpm service:restart   # 重启后台服务
pnpm service:stop      # 停止后台服务
pnpm service:uninstall # 停止服务并注销计划任务
```

### 4. 接口说明

- **`GET /health`**：探活与运行状态
  ```json
  {
    "ok": true,
    "engine": "demucs-onnx-v1",
    "provider": "webgpu",
    "model": "htdemucs-dml.onnx",
    "modelReady": true,
    "basicPitchReady": true,
    "sessionLoaded": false,
    "busy": false,
    "queueSize": 0
  }
  ```

- **`POST /analyze`**：上传原始音频并同步返回 `AnalysisResult` JSON
  ```bash
  curl -X POST http://127.0.0.1:3100/analyze \
    -H "X-Worker-Token: your-token" \
    -F "file=@song.flac"
  ```

## 典型硬件表现（4.5 分钟 / 3 分钟歌曲）
- **Windows + AMD RX 5700（WebGPU `webgpu`，`overlap=0.12`~`0.25`）**：4.5 分钟约 **23~28 秒**、3 分钟约 **15~18 秒**，与 CPU 误差 `RMSE = 0.000001`，峰值显存 ~2 GB（空闲 2 分钟自动释放）
- **多核 CPU（`cpu`）**：4.5 分钟约 **67 秒**、3 分钟约 **45 秒**（若硬件加速后端发生数值溢出会自动无缝降级至 CPU）
