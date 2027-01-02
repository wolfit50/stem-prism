# stem-prism

English | [简体中文](./README.zh-CN.md)

A standalone, zero-Python **HTDemucs ONNX 4-stem audio analysis worker** designed as an optional external compute node for [Beat Journey](https://www.wilf.cn/projects/beat-journey) (supporting Windows WebGPU / DirectML GPUs, optional CUDA, macOS CoreML, and multi-core Linux CPU).

Upload a raw audio file (MP3 / M4A / FLAC / WAV) to decode it locally via FFmpeg, run sliding-window 4-stem separation (`drums / bass / other / vocals`) with `onnxruntime-node`, extract multi-band FFT rhythm and pitch features, and return a compact `AnalysisResult` JSON (a few dozen KB). Uploaded files are written only to the OS temp directory for decoding and deleted immediately after the request completes—**no separated stem audio is ever saved to disk**.

## Quick Start

### 1. Prerequisites
- Node.js `>= 22.12.0`
- `ffmpeg` available on `PATH` (or configured via `FFMPEG_PATH` in `.env`)
- A single-file 4-stem HTDemucs ONNX model placed at `models/htdemucs-dml.onnx` (`models/*.onnx` is git-ignored). You can download and verify all models automatically with `pnpm model:download` (or pick one: `pnpm model:download htdemucs|basic-pitch|scnet-tran`):
  - Recommended for Windows WebGPU / DirectML (AMD / NVIDIA / Intel): [`ferrite-stems/htdemucs-onnx-dml`](https://huggingface.co/ferrite-stems/htdemucs-onnx-dml) (MIT, ~354 MB)
  - Cross-platform alternative: [`StemSplitio/htdemucs-onnx`](https://huggingface.co/StemSplitio/htdemucs-onnx) (`htdemucs.onnx` ~316 MB or `htdemucs_fp16weights.onnx` ~166 MB)
- **Optional (strongly recommended)**: Download Spotify Basic Pitch's lightweight ONNX model (~225 KB, Apache-2.0, [`spotify/basic-pitch` `nmp.onnx`](https://github.com/spotify/basic-pitch/blob/main/basic_pitch/saved_models/icassp_2022/nmp.onnx)) and place it at `models/basic-pitch.onnx`. It runs 88-key polyphonic transcription on the `other` stem on CPU, then applies top-line melody folding and range clamping to emit `otherNotes` (`midi: 40~96` / E2–C7, with optional `chord` flags). Automatically skipped if the model is missing or `BASIC_PITCH_ENABLED=false`.

### 2. Install, Run, and Verify

```bash
pnpm install
cp .env.example .env
pnpm dev
```

Production mode:

```bash
pnpm build
pnpm start
```

Typecheck and tests:

```bash
pnpm typecheck
pnpm test
```

### 3. Environment Variables & Security

See `.env.example` for the full template:

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | HTTP bind address |
| `PORT` | `3100` | HTTP port |
| `WORKER_TOKEN` | empty | Optional auth token checked via `X-Worker-Token` header (disabled when empty) |
| `DEMUCS_MODEL_PATH` | `./models/htdemucs-dml.onnx` | Path to the single-file 4-stem HTDemucs ONNX model |
| `STEM_EXECUTION_PROVIDER` | `auto` | Shared backend for all stem models: `auto` (Windows: `webgpu→dml→cpu`, macOS: `coreml→cpu`, Linux: `cpu`) \| `webgpu` \| `dml` \| `cuda` \| `coreml` \| `cpu` |
| `STEM_IDLE_RELEASE_MS` | `120000` | Shared idle timeout (ms) before releasing the ONNX session and VRAM |
| `DEMUCS_OVERLAP` | `0.25` | HTDemucs sliding-window overlap ratio (`0.1`–`0.5`) |
| `BASIC_PITCH_MODEL_PATH` | `./models/basic-pitch.onnx` | Path to the optional Basic Pitch ONNX model |
| `BASIC_PITCH_ENABLED` | `true` | Enable or disable `otherNotes` transcription |
| `MAX_UPLOAD_MB` | `150` | Maximum uploaded file size (MB) |
| `FFMPEG_PATH` | empty | Custom path to the `ffmpeg` executable (defaults to `PATH`) |

> [!WARNING]
> By default the server binds to `0.0.0.0` with an empty `WORKER_TOKEN` (authentication disabled). For local-only use, set `HOST=127.0.0.1`. When exposing the worker over a LAN, tunnel, or the public internet, **always configure a strong `WORKER_TOKEN`**.

### 4. Background Service

On Windows, running silently via Task Scheduler in the **interactive user session (Session 1)** avoids both console windows and Session 0 isolation issues that prevent WebGPU / DX12 GPU access:

```bash
pnpm build
pnpm service:install   # Register silent auto-start on logon and start now (task: StemPrismWorker)
pnpm service:start     # Start the registered scheduled task
pnpm service:status    # Show task status, PID, and /health probe result
pnpm service:logs      # Tail recent logs (logs/stem-prism.log, auto-rotates at >10 MB)
pnpm service:restart   # Restart the background worker
pnpm service:stop      # Stop the background worker
pnpm service:uninstall # Stop the worker and remove the scheduled task
```

On Linux and macOS, manage `node dist/index.js` with `systemd` or `launchd`, respectively.

### 5. HTTP API

- **`GET /health`**: Liveness and runtime status (`ok` equals `modelReady`)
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

- **`POST /analyze`**: Upload an audio file via `multipart/form-data` (reads the first file part) and return `AnalysisResult` JSON synchronously
  ```bash
  curl -X POST http://127.0.0.1:3100/analyze \
    -H "X-Worker-Token: your-token" \
    -F "file=@song.flac"
  ```
  - Common error codes: `400` (not multipart or missing audio file), `401` (invalid token), `413` (exceeds `MAX_UPLOAD_MB`), `503` (HTDemucs model not ready).
  - Response fields: `version`, `analysisEngine`, `bpm`, `beats`, `onsets`, `energyCurve`, `segments`, `duration`, `sampleRate`, plus stem-derived fields `kickOnsets`, `snareOnsets`, `crashOnsets`, `bassOnsets`, `vocalOnsets`, `melodyOnsets`, `pitchCentroids`, `lowEnergyCurve`, `vocalNotes`, and `otherNotes` (included only when Basic Pitch is enabled and detects notes). `spectralFlux` is marked `@deprecated` and is always an empty array.

## Reference Hardware Performance (4.5-min / 3-min track)
- **Windows + AMD RX 5700 (WebGPU `webgpu`, `overlap=0.12`–`0.25`)**: ~**23–28 s** for 4.5 min / ~**15–18 s** for 3 min, `RMSE = 0.000001` vs. CPU, ~2 GB peak VRAM (auto-released after 2 min idle)
- **Multi-core CPU (`cpu`)**: ~**67 s** for 4.5 min / ~**45 s** for 3 min (hardware-accelerated backends automatically fall back to CPU on numerical overflow or runtime errors)

## License & Third-Party Models
This project's source code is licensed under the [MIT License](./LICENSE).

No model weights are bundled in this repository. Please download them separately and comply with each model's license:
- HTDemucs ONNX: [`ferrite-stems/htdemucs-onnx-dml`](https://huggingface.co/ferrite-stems/htdemucs-onnx-dml) (MIT, inherited from Meta's Demucs weights) / [`StemSplitio/htdemucs-onnx`](https://huggingface.co/StemSplitio/htdemucs-onnx)
- Basic Pitch: [`spotify/basic-pitch`](https://github.com/spotify/basic-pitch) (Apache-2.0)
