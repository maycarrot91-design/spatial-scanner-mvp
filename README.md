# Spatial Scanner MVP

Pure-software RGB 3D spatial reconstruction pipeline targeting indoor room quality comparable to iPad 3D Scanner App / Polycam, engineered to run on a local Linux PC with **8 GB VRAM / 15 GB RAM**.

## Architecture

### 1. Offline Multi-Room Hybrid Pipeline (`v8`) — `run_v8_hybrid.py`
Best quality for handheld smartphone videos across multiple rooms:
1. **Motion-adaptive dense keyframing** (`src/sfm_da3_pipeline.py`) — 2× sampling density on fast turns/doorways without temporal blackouts.
2. **Two-pass self-calibrating PyCOLMAP SfM** — recovers true wide-angle focal length & radial distortion (`SIMPLE_RADIAL`).
3. **DA3-Large doorway bridging** — merges separated rooms via `SO(3)` rotation averaging + COLMAP sparse 3D depth scale locking.
4. **Pose-conditioned DA3-Large dense depth** (`backbone bf16` + `head fp32`, `window=12, overlap=3`, ~3.25 GB peak VRAM) + per-frame COLMAP 3D sparse-depth scale locking.
5. **Memory-safe Open3D `VoxelBlockGrid` TSDF** (`block_resolution=8`, `src/fuse_mesh.py`) + flying-pixel & true DA3 confidence filtering (`conf - 1.0 >= 0.08`).
6. **Streaming exposure-equalized 4K UV texture baking** (`xatlas`, `src/texture_bake.py`) exporting `mesh_textured.glb`, `.obj`, and `albedo.png`.

### 2. Two-Stage Mobile + PC Pipeline (`v9`) — ARCore + Live Preview + One-Click Global Refinement
- **Phase 1 — Live Capture & Preview** (`realtime_server.py`, `src/streaming_engine.py`, `web/index.html`, `mobile/android-arcore/`):
  - Native **Android ARCore client** (`mobile/android-arcore/`): streams gravity-upright `1280×720` JPEGs (`0/90/180/270°` auto-rotation), sensor-aligned `opengl_c2w` 6DoF poses, intrinsics `K`, and metric depth anchors (ARCore Depth API 16-bit depth or sparse point cloud fallback).
  - **FastAPI + WebSocket server** (`realtime_server.py`): non-blocking per-viewer drop-oldest queues with dual-tier `SP3D` binary broadcasts (desktop `≤45k` pts / mobile `≤16k` pts), self-signed LAN HTTPS auto-generation, ARCore metric anchor scaling, overlap depth continuity, and relocalization jump guard (`>0.60 m`).
  - **Zero-CDN WebGL2 Viewer & Fallback Scanner** (`web/index.html`): live point cloud & trajectory preview on PC/phone, on-demand rendering, eco-mode, Wake Lock, and one-click `v9` refinement trigger.
- **Phase 2 — One-Click Global Refinement** (`run_v9_refine.py`):
  - Triggered via `POST /api/session/refine` (or CLI). Automatically selects `da3-large` (`win=12, res=504`) or `da3-base` (`win=8, res=448`) based on free VRAM.
  - Runs gravity-upright rectification → two-pass PyCOLMAP global BA + shared-camera merge + doorway bridging → **ARCore IMU gravity leveling** (`SO(3)` trimmed Procrustes) → local-step metric scale lock → pose-conditioned DA3 → metric TSDF re-fusion → 2K/4K UV texture bake.
  - Outputs `mesh_textured.glb`, `dollhouse_verify.png`, `compare_live_vs_v9.png`, and `v9_report.json`.

## Setup

### Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install fastapi "uvicorn[standard]" websockets pycolmap evo xatlas trimesh open3d opencv-python scipy matplotlib

# Clone external Depth-Anything-3 dependency into third_party/
mkdir -p third_party
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git third_party/Depth-Anything-3
pip install --no-deps --no-build-isolation -e third_party/Depth-Anything-3
```

### Run Offline Multi-Room Reconstruction (`v8`)
```bash
.venv/bin/python run_v8_hybrid.py \
  --videos data/video1.mp4 data/video2.mp4 \
  --output-dir data/multiroom_v8_hybrid
```

### Run Live ARCore Server + One-Click Refinement (`v9`)
```bash
.venv/bin/python realtime_server.py
```
- Open `https://<PC_LAN_IP>:8443/` in a desktop browser for the live 3D viewer.
- Open `mobile/android-arcore/` in **Android Studio** (JDK 21 recommended for Kotlin 1.9.24), build/install to an ARCore-supported Android phone on the same Wi-Fi LAN, enter `https://<PC_LAN_IP>:8443`, tap **Start Scan**, then tap **Refine v9** after scanning.

### Replay Test Harness
```bash
.venv/bin/python stream_replay.py \
  --url wss://127.0.0.1:8443 \
  --cameras data/multiroom_v8_hybrid/mesh/cameras.json \
  --max-frames 20 --mode posed
```

## Project Layout
```
spatial-scanner-mvp/
├── run_v8_hybrid.py          # v8 offline multi-room hybrid SfM + DA3-Large pipeline
├── run_v9_refine.py          # v9 Phase-2 ARCore gravity-leveled global refinement
├── realtime_server.py        # FastAPI + WebSocket server (live ingest, dual-tier viewer, refine API)
├── stream_replay.py          # End-to-end WebSocket replay test harness
├── src/
│   ├── sfm_da3_pipeline.py   # Dense keyframes, PyCOLMAP, DA3 doorway bridge, posed DA3
│   ├── streaming_engine.py   # Incremental DA3 + Open3D VoxelBlockGrid engine
│   ├── fuse_mesh.py          # Memory-safe TSDF fusion, mesh cleanup, GLB export
│   ├── texture_bake.py       # xatlas UV unwrap & streaming exposure-equalized baking
│   ├── depth_refine.py       # Edge/flying-pixel filtering utilities
│   ├── geometry_backends.py  # Windowing & Sim(3) helpers
│   ├── global_ba.py          # Earlier global optimization experiments
│   ├── keyframes.py          # Keyframe selection helpers
│   ├── scale_align.py        # Scale alignment utilities
│   ├── session_merge.py      # Multi-session merge helpers
│   └── make_synthetic_scene.py
├── web/
│   └── index.html            # Zero-CDN WebGL2 live viewer & fallback mobile scanner
└── mobile/
    └── android-arcore/       # Native Kotlin + ARCore + OkHttp 6DoF capture client
```

## Status & Known Limitations
- **Offline `v8` / `v9` refinement** produces clean, globally consistent, single-story leveled multi-room reconstructions with high UV coverage (~97–99%).
- **Live real-time preview** is currently best treated as a coverage preview while scanning; real-time frame-by-frame fusion still lags significantly behind offline global BA (`v9` refinement) for large multi-room loops and drift-free geometric consistency.
- Mirror/glass surfaces can create virtual reflection geometry behind the mirror plane.
