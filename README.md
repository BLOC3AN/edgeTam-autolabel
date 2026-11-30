# EdgeTAM AutoLabel (Pure Rust Engine)

Pure Rust inference & one-shot auto-labeling engine for **EdgeTAM** + **DINOv3 ViT-S/16** + **OSNet x0.25 INT8**, powered by [Candle](https://github.com/huggingface/candle) (CPU & CUDA) and [Axum](https://github.com/tokio-rs/axum).

No C/C++ build dependencies (`CMake`, `ggml`, submodules) and no Python/PyTorch runtime required on the inference server.

---

## Features

- **Pure Rust EdgeTAM Core (`src/model/`):**
  - `RepViT` backbone + `FPN` neck (`repvit.rs`, `fpn.rs`)
  - `SamPromptEncoder` + `SamMaskDecoder` with GEMM-based `Deconv2x2` (`prompt_encoder.rs`, `mask_decoder.rs`)
  - Memory & Tracking subsystem: `MemoryEncoder`, `PerceiverResampler`, `MemoryAttention` (2D Axial RoPE), `VisualTracker` (`memory_encoder.rs`, `perceiver.rs`, `memory_attention.rs`, `tracker.rs`)
  - Memory-mapped `.safetensors` loading (`VarBuilder::from_mmaped_safetensors`)
- **OSNet x0.25 INT8 Re-ID (`src/osnet.rs`):**
  - `MaskCropper`: removes background using EdgeTAM masks (replaces background with ImageNet mean) before resizing to `128×256`
  - `QuantizedConv2d` symmetric INT8 weights (~126 KB backbone in memory) with F32 embedding head (512-dim L2-normalized)
- **DINOv3 ViT-S/16 Dense Semantic Encoder (`src/dinov3.rs`):**
  - Pure Rust Candle implementation of `dinov3-vits16-pretrain-lvd1689m` (`384`-dim, `12` layers, `6` heads, `patch_size=16`, `4` register tokens, `2D Axial RoPE`, `LayerScale`)
  - Shared single-pass dense feature map (`40×40×384` at `640×640`) across all objects in a session; gracefully falls back to EdgeTAM FPN if `DINOV3_MODEL_PATH` is unset
- **2-Layer Multi-Session & Multi-Object One-Shot AutoLabel (`src/autolabel.rs`):**
  - **Multi-Session (`session_id` + TTL):** Each user/job has an isolated session in `AutoLabelSessionManager` with automatic TTL cleanup (`SESSION_TTL_SECS=1800` by default) and `DELETE /autolabel/session/{session_id}`.
  - **Multi-Object (`object_id`):** Enroll multiple objects in 1 image (`exemplars: [{ object_id, bbox }]`); **EdgeTAM + DINOv3 run once per image** and are shared across all objects, followed by cross-object overlap resolution (IoU > 0.50 keeps the highest `s_final`).
  - **Multi-Prototype Background Bank:** Extracts up to 8 diverse background centroids (`Farthest-Point Sampling + spherical K-Means`) from outside the exemplar mask while filtering out duplicate foreground copies (`cos > 0.72`).
  - **Adaptive SAHI & SLIC-Guided Boundary Snapping:** Automatically switches to `2×2` overlapping tiles (with exemplar-sized auto-overlap and border-aware Global NMS) when the exemplar is small (`< 5` feature cells), and refines Layer 1 proposals to pixel-accurate superpixel boundaries via Pure Rust SLIC (`src/slic.rs`).
  - **Layer 1 (Contrastive Proposal):** Foreground-vs-background contrastive heatmap (`s_fg - s_bg`) + scale-adaptive dynamic peak detection + priority-flood watershed + SLIC boundary snapping (supports multi-instance up to 24 candidates/frame).
  - **Layer 2 (Verification & Refinement):** Largest-component mask cleanup + PVS pass-2 tight-box refinement (with centroid prompt) + discriminative `s_fg - s_bg` gate + strict ref verification (`s_fpn`, `s_bg`, `s_reid`, `s_scale`, relative margin & NMS).
- **Extra Vision Utilities:**
  - Pure Rust **SLIC superpixels** (`src/slic.rs`, `POST /slic`)
  - Zero-shot **Find Similar Objects** (`src/similar.rs`, `POST /find_similar`)
- **HTTP Service (`src/bin/server.rs`) & Local OpenCV Clients (`examples/`):**
  - Run `edgetam-server` on a headless GPU server and connect from a local machine over SSH tunnel.

---

## Measured Resource Footprint (Tesla V100 16GB, CUDA 12.2)

| Metric | Value |
|---|---|
| GPU VRAM (`edgetam-server`) | **~606 MiB** |
| Host RAM (RSS) | **~464 MB** |
| Binary (`target/release/edgetam-server`) | **47 MB** |
| `models/edgetam.safetensors` | **53 MB** |
| `models/osnet_x0_25.safetensors` | **796 KB** (~126 KB INT8 backbone) |

---

## Quick Start

### 1. Configure `.env`

Copy `.env.example` to `.env` and adjust as needed:

```bash
cp .env.example .env
```

Key variables:
- `CUDA_VISIBLE_DEVICES=3` (pin to a specific GPU)
- `CUDA_HOME=/usr/local/cuda-12.2` (match host NVIDIA driver)
- `EDGETAM_DEVICE=cuda` (`cuda` or `cpu`)
- `EDGETAM_IMG_SIZE=1024`
- `EDGETAM_MODEL_PATH=./models/edgetam.safetensors`
- `DINOV3_MODEL_PATH=./models/dinov3_vits16.safetensors`
- `SERVER_HOST=127.0.0.1`
- `SERVER_PORT=8091`
- `SESSION_TTL_SECS=1800`

Place weights in `./models/`:
- `./models/edgetam.safetensors`
- `./models/osnet_x0_25.safetensors`

### 2. Build & Test

```bash
# CPU
cargo test
cargo build --release --bin edgetam-server

# CUDA (example pinning GPU 3)
CUDA_VISIBLE_DEVICES=3 cargo test --features cuda
CUDA_VISIBLE_DEVICES=3 cargo build --release --features cuda --bin edgetam-server
```

### 3. Run Inference Server

**Bare-metal (systemd / direct binary):**
```bash
CUDA_VISIBLE_DEVICES=3 ./target/release/edgetam-server
```

**Docker Compose (CUDA 12.2, pinned to GPU 3):**
```bash
docker compose up -d --build
```
> Note: `Dockerfile` defaults to `CUDA_COMPUTE_CAP=70` (Tesla V100). For other GPUs, set `CUDA_COMPUTE_CAP` in `.env` (e.g. `80` for A100, `86` for RTX 3090, `89` for RTX 4090) and adjust `device_ids` in `docker-compose.yml`.

If running on a remote headless server, forward the port to your local machine:

```bash
ssh -N -L 8091:127.0.0.1:8091 <remote-host>
```

---

## HTTP API Endpoints

- `GET /health` — Server status, active device, `model_loaded`, `img_size`, `active_sessions`
- `POST /segment` — Single-frame PVS segmentation (`image_base64`, `pos_points`, `neg_points`, `bbox`)
- `POST /track/init` — Initialize visual tracker on frame 0
- `POST /track/propagate` — Propagate tracked instances to the next frame
- `POST /track/reset` — Reset tracker state
- `POST /slic` — SLIC superpixel segmentation (`boundary_png_base64`)
- `POST /find_similar` — Zero-shot similar-object proposals on the current frame
- `POST /reid/extract` — Mask-filtered crop + OSNet INT8 512-dim Re-ID embedding
- `POST /autolabel/enroll` — Enroll 1 or many exemplar objects into a session (`session_id`, `image_base64`, `exemplars: [{ object_id, bbox }]`, or legacy `exemplar_box`, optional `params`)
- `POST /autolabel/predict` — Predict all enrolled objects (or a subset via `object_ids`) in a `session_id` with single shared image encoding
- `DELETE /autolabel/session/{session_id}` — Immediately release a session's memory

---

## Local Client Scripts (`examples/`)

- **Multi-Object One-Shot Batch AutoLabel** (press `0`-`9` to pick `class_id`, drag 1 or more exemplar boxes, auto-label entire dataset to YOLO `.txt` with live preview):
  ```bash
  python3 examples/batch_autolabel.py --images-dir ./data --out-dir ./labels_auto
  ```
- **Interactive Sequence Tracker** (draw box, step/auto-propagate frames):
  ```bash
  python3 examples/autolabel_client.py --images-dir ./data --out-dir ./labels --class-id 0
  ```
- **YOLO Label Viewer** (review labeled images, press `d` to delete bad labels):
  ```bash
  python3 examples/view_labels.py --images-dir ./data --labels-dir ./labels_auto
  ```

---

## Project Layout

```text
├── Cargo.toml
├── .env.example
├── src/
│   ├── lib.rs              # Public library exports
│   ├── main.rs             # CLI entrypoint
│   ├── bin/server.rs       # Axum HTTP service (edgetam-server)
│   ├── config.rs           # .env configuration loader
│   ├── error.rs            # Unified EdgeTamError
│   ├── types.rs            # Geometry, Mask, Detection, PVS & Tracker types
│   ├── engine.rs           # High-level EdgeTamEngine
│   ├── tracker.rs          # VisualTracker & mask post-processing
│   ├── slic.rs             # Pure Rust SLIC superpixels
│   ├── similar.rs          # Cosine heatmap + peak + watershed finder
│   ├── osnet.rs            # MaskCropper & OSNet x0.25 INT8 Re-ID
│   ├── autolabel.rs        # 2-Layer One-Shot AutoLabeler
│   └── model/              # RepViT, FPN, PromptEncoder, MaskDecoder, Memory, Perceiver
├── tests/                  # CPU & CUDA integration tests
└── examples/               # OpenCV client tools for local visualization
```

## License

MIT — see [LICENSE](LICENSE).
