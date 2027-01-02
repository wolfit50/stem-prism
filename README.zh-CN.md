# stem-prism

[English](./README.md) | 简体中文

独立、零 Python 依赖的 **HTDemucs ONNX 4 分轨音频分析服务**，作为 [Beat Journey](https://www.wilf.cn/projects/beat-journey) 的可选外部算力节点（支持 Windows WebGPU / DirectML 独显、可选 CUDA、macOS CoreML 与 Linux 多核 CPU）。

上传原始音频文件（MP3 / M4A / FLAC / WAV），本地通过 FFmpeg 解码 + `onnxruntime-node` 滑窗 4 分轨（`drums / bass / other / vocals`）+ 多频段 FFT 特征提取，仅返回几十 KB 的标准 `AnalysisResult` JSON；原始上传文件仅在解码期间写入系统临时目录并在请求结束后自动删除，**零分轨音频落盘**。

## 快速开始

### 1. 准备环境
- Node.js `>= 22.12.0`
- 系统 `PATH` 中可用的 `ffmpeg`（或通过 `.env` 的 `FFMPEG_PATH` 指定）
- 准备单文件 4 轨 HTDemucs ONNX 模型并放入 `models/htdemucs-dml.onnx`（`models/*.onnx` 不入库）。可直接运行 `pnpm model:download` 自动下载并校验 SHA-256（也可按需指定 `pnpm model:download htdemucs|basic-pitch|scnet-tran`）：
  - Windows WebGPU / DirectML（AMD / NVIDIA / Intel）推荐：[`ferrite-stems/htdemucs-onnx-dml`](https://huggingface.co/ferrite-stems/htdemucs-onnx-dml)（MIT，约 354 MB）
  - 跨平台通用：[`StemSplitio/htdemucs-onnx`](https://huggingface.co/StemSplitio/htdemucs-onnx)（标准 `htdemucs.onnx` 约 316 MB 或 `htdemucs_fp16weights.onnx` 约 166 MB）
- **可选增强（强烈推荐）**：下载 Spotify Basic Pitch 官方轻量 ONNX 模型（约 225 KB，Apache-2.0，[`spotify/basic-pitch` `nmp.onnx`](https://github.com/spotify/basic-pitch/blob/main/basic_pitch/saved_models/icassp_2022/nmp.onnx)）并放至 `models/basic-pitch.onnx`。服务会在 CPU 上对 `other` 轨进行 88 键复音转录，经 Top-Line 主旋律折叠与音域裁剪后输出 `otherNotes`（`midi: 40~96` / E2~C7，附带可选 `chord` 标记）供 4K / 跑酷 / 冲刺使用；模型缺失或设置 `BASIC_PITCH_ENABLED=false` 时自动跳过。

### 2. 安装、启动与校验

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

开发校验：

```bash
pnpm typecheck
pnpm test
```

### 3. 环境变量与安全说明

完整模板见 `.env.example`，常用配置项：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | HTTP 监听地址 |
| `PORT` | `3100` | HTTP 监听端口 |
| `WORKER_TOKEN` | 空 | 可选鉴权 Token（通过请求头 `X-Worker-Token` 校验；留空则不校验） |
| `DEMUCS_MODEL_PATH` | `./models/htdemucs-dml.onnx` | 单文件 4 轨 HTDemucs ONNX 模型路径 |
| `STEM_EXECUTION_PROVIDER` | `auto` | 通用推理后端：`auto`（Windows `webgpu→dml→cpu`，macOS `coreml→cpu`，Linux `cpu`）\| `webgpu` \| `dml` \| `cuda` \| `coreml` \| `cpu` |
| `STEM_IDLE_RELEASE_MS` | `120000` | 通用空闲自动释放 ONNX Session / 显存的超时时间（毫秒） |
| `DEMUCS_OVERLAP` | `0.25` | HTDemucs 滑窗重叠率（`0.1` ~ `0.5`） |
| `BASIC_PITCH_MODEL_PATH` | `./models/basic-pitch.onnx` | 可选 Basic Pitch ONNX 模型路径 |
| `BASIC_PITCH_ENABLED` | `true` | 是否启用 `otherNotes` 转录 |
| `MAX_UPLOAD_MB` | `150` | 单文件最大上传体积（MB） |
| `FFMPEG_PATH` | 空 | 自定义 `ffmpeg` 可执行文件路径（留空则使用系统 `PATH`） |

> [!WARNING]
> 默认配置监听 `0.0.0.0` 且 `WORKER_TOKEN` 为空（不启用鉴权）。仅本机使用时建议将 `HOST` 改为 `127.0.0.1`；暴露到局域网、内网穿透或公网环境时，**请务必配置强 `WORKER_TOKEN`**。

### 4. 后台常驻服务

Windows 下建议使用系统自带任务计划程序在**用户交互会话（Session 1）**中静默常驻，既无命令行黑框，又避免 Windows 系统服务 Session 0 隔离导致 WebGPU / DX12 独显不可用：

```bash
pnpm build
pnpm service:install   # 注册开机登录自动静默运行并立即启动（任务名 StemPrismWorker）
pnpm service:start     # 启动已注册的后台任务
pnpm service:status    # 查看任务状态、PID 与 /health 探活
pnpm service:logs      # 查看最近运行日志（logs/stem-prism.log，>10MB 自动轮转）
pnpm service:restart   # 重启后台服务
pnpm service:stop      # 停止后台服务
pnpm service:uninstall # 停止服务并注销计划任务
```

Linux / macOS 请分别使用 `systemd` 或 `launchd` 托管 `node dist/index.js`。

### 5. 接口说明

- **`GET /health`**：探活与运行状态（`ok` 等价于 `modelReady`）
  ```json
  {
    "ok": true,
    "engine": "demucs-onnx-v1",
    "provider": "webgpu",
    "model": "htdemucs-dml.onnx",
    "modelReady": true,
    "basicPitchReady": true,
    "sessionLoaded": false,
    "authRequired": false,
    "authOk": true,
    "busy": false,
    "queueSize": 0
  }
  ```

- **`POST /analyze`**：以 `multipart/form-data` 上传原始音频（读取首个文件字段）并同步返回 `AnalysisResult` JSON
  ```bash
  curl -X POST http://127.0.0.1:3100/analyze \
    -H "X-Worker-Token: your-token" \
    -F "file=@song.flac"
  ```
  - 常见错误状态码：`400`（非 multipart 或缺少音频文件）、`401`（Token 校验失败）、`413`（超过 `MAX_UPLOAD_MB`）、`503`（HTDemucs 模型未就绪）。
  - 返回核心字段：`version`、`analysisEngine`、`bpm`、`beats`、`onsets`、`energyCurve`、`segments`、`duration`、`sampleRate`，以及分轨派生字段 `kickOnsets`、`snareOnsets`、`crashOnsets`、`bassOnsets`、`vocalOnsets`、`melodyOnsets`、`pitchCentroids`、`lowEnergyCurve`、`vocalNotes`、`otherNotes`（仅在 Basic Pitch 启用且检出音符时返回）。`spectralFlux` 已标记为 `@deprecated`，恒为空数组。

## 典型硬件表现（4.5 分钟 / 3 分钟歌曲）
- **Windows + AMD RX 5700（WebGPU `webgpu`，`overlap=0.12`~`0.25`）**：4.5 分钟约 **23~28 秒**、3 分钟约 **15~18 秒**，与 CPU 误差 `RMSE = 0.000001`，峰值显存 ~2 GB（空闲 2 分钟自动释放）
- **多核 CPU（`cpu`）**：4.5 分钟约 **67 秒**、3 分钟约 **45 秒**（若硬件加速后端发生数值溢出或运行时异常，会自动无缝降级至 CPU）

## 许可证与第三方模型
本项目源码基于 [MIT License](./LICENSE) 开源。

本仓库不包含任何模型权重文件。请自行下载所需模型并遵循各自仓库的许可证：
- HTDemucs ONNX：[`ferrite-stems/htdemucs-onnx-dml`](https://huggingface.co/ferrite-stems/htdemucs-onnx-dml)（MIT，继承自 Meta Demucs 原权重协议） / [`StemSplitio/htdemucs-onnx`](https://huggingface.co/StemSplitio/htdemucs-onnx)
- Basic Pitch：[`spotify/basic-pitch`](https://github.com/spotify/basic-pitch)（Apache-2.0）
