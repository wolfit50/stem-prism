# stem-prism

独立、零 Python 依赖的 **HTDemucs ONNX 4 分轨音频分析服务**，作为 [Beat Journey](https://github.com/wolfit50/best-journey) 的可选外部算力节点（支持 Windows DirectML 独显、Linux/macOS 多核 CPU 与 CoreML）。

上传原始音频文件（MP3 / M4A / FLAC / WAV），本地通过 FFmpeg 解码 + `onnxruntime-node` 滑窗 4 分轨（`drums / bass / other / vocals`）+ 多频段 FFT 特征提取，仅返回几十 KB 的标准 `AnalysisResult` JSON，**零分轨音频落盘**。

## 快速开始

### 1. 准备环境
- Node.js `>= 22.12.0`
- 系统 `PATH` 中可用的 `ffmpeg`（或通过 `.env` 的 `FFMPEG_PATH` 指定）
- 准备单文件 4 轨 HTDemucs ONNX 模型并放入 `models/htdemucs-dml.onnx`（模型不进 Git）：
  - Windows DirectML（AMD / NVIDIA / Intel）推荐：`ferrite-stems/htdemucs-onnx-dml`
  - 跨平台通用：`StemSplitio/htdemucs-onnx`（标准 316 MB 或 fp16 权重版 166 MB）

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

### 3. 接口说明

- **`GET /health`**：探活与运行状态
  ```json
  {
    "ok": true,
    "engine": "demucs-onnx-v1",
    "provider": "dml",
    "model": "htdemucs-dml.onnx",
    "modelReady": true,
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

## 典型硬件表现（3.5 分钟歌曲）
- **Windows + AMD RX 5700（DirectML `dml`）**：约 **10~15 秒**，峰值显存 ~2 GB（空闲 2 分钟自动释放）
- **Linux 多核 AVX2 CPU（`cpu`）**：约 **25~50 秒**
