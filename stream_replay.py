"""End-to-end streaming replay harness for realtime_server.py.

Reads keyframes from a `cameras.json` (e.g., data/multiroom_v8_hybrid/mesh/cameras.json),
rescales K to match the transmitted JPEG resolution, streams binary packets to
`/ws/ingest`, listens to `SP3D` binary broadcasts on `/ws/viewer`, and triggers
`POST /api/session/finish` to verify the exported `mesh.glb`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import ssl
import struct
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import trimesh
import websockets


def pack_packet(header: Dict, jpeg_bytes: bytes) -> bytes:
    hdr_bytes = json.dumps(header).encode("utf-8")
    return struct.pack(">I", len(hdr_bytes)) + hdr_bytes + jpeg_bytes


def rescale_K(K: np.ndarray, src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    out = np.asarray(K, dtype=np.float64).copy()
    sx = float(dst_w) / max(float(src_w), 1.0)
    sy = float(dst_h) / max(float(src_h), 1.0)
    out[0, 0] *= sx
    out[0, 2] *= sx
    out[1, 1] *= sy
    out[1, 2] *= sy
    return out


def http_post_json(url: str, ssl_ctx: ssl.SSLContext | None) -> Dict:
    req = urllib.request.Request(url, method="POST", data=b"")
    with urllib.request.urlopen(req, context=ssl_ctx, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def run_replay(args: argparse.Namespace) -> None:
    base_ws = args.url.rstrip("/")
    if base_ws.startswith("wss://"):
        base_http = "https://" + base_ws[len("wss://") :]
        ssl_ctx = ssl._create_unverified_context()
    elif base_ws.startswith("ws://"):
        base_http = "http://" + base_ws[len("ws://") :]
        ssl_ctx = None
    else:
        raise ValueError(f"Expected ws:// or wss:// URL, got {args.url}")

    cams_path = Path(args.cameras)
    cam_data = json.loads(cams_path.read_text(encoding="utf-8"))
    frames = cam_data["frames"][: args.max_frames]
    if not frames:
        raise RuntimeError(f"No frames found in {cams_path}")

    if args.reset:
        res = http_post_json(f"{base_http}/api/session/reset", ssl_ctx)
        print(f"[Replay] Session reset: {res}")

    viewer_stats: List[Dict] = []
    stop_viewer = asyncio.Event()

    async def viewer_loop():
        async with websockets.connect(f"{base_ws}/ws/viewer", ssl=ssl_ctx, max_size=32 * 1024 * 1024) as vws:
            while not stop_viewer.is_set():
                try:
                    msg = await asyncio.wait_for(vws.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if isinstance(msg, (bytes, bytearray)) and len(msg) >= 28 and msg[:4] == b"SP3D":
                    _, n_pts, n_cams, cx, cy, cz, rad = struct.unpack("<4sII4f", msg[:28])
                    viewer_stats.append(
                        {"bytes": len(msg), "points": int(n_pts), "cams": int(n_cams), "radius": round(rad, 3)}
                    )
                    print(f"  [Viewer SP3D] pts={n_pts}, cams={n_cams}, radius={rad:.2f}, bytes={len(msg)}")

    viewer_task = asyncio.create_task(viewer_loop())
    await asyncio.sleep(0.2)

    latencies_ms: List[float] = []
    try:
        async with websockets.connect(f"{base_ws}/ws/ingest", ssl=ssl_ctx, max_size=16 * 1024 * 1024) as iws:
            for i, f in enumerate(frames):
                rgb_path = Path(f["rgb_path"])
                jpeg_bytes = rgb_path.read_bytes()
                img = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError(f"Failed to decode {rgb_path}")
                h_jpg, w_jpg = img.shape[:2]

                if args.mode == "posed":
                    K_raw = np.asarray(f["K"], dtype=np.float64)
                    K_adj = rescale_K(K_raw, f["width"], f["height"], w_jpg, h_jpg)
                    header = {
                        "pose_convention": "opencv_w2c",
                        "pose": f["w2c"],
                        "K": K_adj.tolist(),
                        "timestamp": float(i) * 0.5,
                    }
                else:
                    header = {"pose_convention": "none", "timestamp": float(i) * 0.5}

                pkt = pack_packet(header, jpeg_bytes)
                t_send = time.time()
                await iws.send(pkt)
                ack_raw = await asyncio.wait_for(iws.recv(), timeout=60.0)
                ack = json.loads(ack_raw)
                rtt_ms = (time.time() - t_send) * 1000.0
                if ack.get("type") == "ack" and ack.get("status") == "integrated":
                    latencies_ms.append(float(ack.get("latency_ms", rtt_ms)))
                print(
                    f"  [Ingest {i + 1:02d}/{len(frames)}] mode={ack.get('mode')} "
                    f"status={ack.get('status')} gpu={ack.get('latency_ms')}ms rtt={rtt_ms:.1f}ms "
                    f"vram={ack.get('vram_gb')}GB"
                )
    finally:
        await asyncio.sleep(0.4)
        stop_viewer.set()
        await viewer_task

    avg_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    max_pts = max((s["points"] for s in viewer_stats), default=0)
    print(f"[Replay] Done {len(frames)} frames | avg_gpu_latency={avg_lat:.1f}ms | previews={len(viewer_stats)} | max_pts={max_pts}")

    fin = http_post_json(f"{base_http}/api/session/finish", ssl_ctx)
    print(f"[Replay] Exported: {json.dumps(fin, ensure_ascii=False)}")

    glb_path = Path(fin["glb_path"])
    assert glb_path.exists(), f"Missing exported GLB: {glb_path}"
    loaded = trimesh.load(str(glb_path), force="mesh")
    print(
        f"[Replay] Trimesh verify: verts={len(loaded.vertices)}, faces={len(loaded.faces)}, "
        f"size={glb_path.stat().st_size} bytes"
    )
    if args.mode == "posed":
        assert max_pts > 5000, f"Expected >5000 preview points, got {max_pts}"
        assert len(loaded.faces) > 5000, f"Expected >5000 faces, got {len(loaded.faces)}"
        assert glb_path.stat().st_size > 100 * 1024, f"GLB too small: {glb_path.stat().st_size}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="ws://127.0.0.1:8443")
    p.add_argument("--cameras", default="data/multiroom_v8_hybrid/mesh/cameras.json")
    p.add_argument("--max-frames", type=int, default=20)
    p.add_argument("--mode", choices=["posed", "unposed"], default="posed")
    p.add_argument("--reset", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run_replay(parse_args()))
