"""FastAPI + WebSocket real-time 3D scanning server (v9 Two-Stage Architecture).

Phase 1 (Live Preview): Receives upright ARCore 6DoF poses + metric depth anchors on
`/ws/ingest`, dispatches non-blocking dual-tier `SP3D` previews to `/ws/viewer?tier=desktop|mobile`.
Phase 2 (One-Click v9 Refine): `/api/session/refine` releases live GPU VRAM, launches
`run_v9_refine.py --model-name auto` asynchronously, and streams stage progress via
`/api/session/refine/status`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import socket
import struct
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from src.streaming_engine import StreamingReconstructor

ROOT_DIR = Path(__file__).resolve().parent
WEB_INDEX = ROOT_DIR / "web" / "index.html"
CERTS_DIR = ROOT_DIR / "certs"
OUT_ROOT = ROOT_DIR / "data" / "live_sessions"
REFINE_SCRIPT = ROOT_DIR / "run_v9_refine.py"

DESKTOP_PREVIEW_MAX = 45000
MOBILE_PREVIEW_MAX = 16000
DESKTOP_PREVIEW_INTERVAL = 0.6
MOBILE_PREVIEW_INTERVAL = 1.2
VIEWER_SEND_TIMEOUT = 2.5

_STAGE_RE = re.compile(r"(\[\d+/6\].*)")


def detect_lan_ip() -> str:
    """Detect real LAN IPv4 (skipping TUN 198.18.x.x, docker0, and libvirt bridges)."""
    try:
        out = subprocess.check_output(["ip", "-4", "-o", "addr", "show"], text=True, stderr=subprocess.DEVNULL)
        candidates: List[str] = []
        for line in out.splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            iface, cidr = parts[1], parts[3]
            ip = cidr.split("/")[0]
            if ip.startswith("127.") or ip.startswith("198.18.") or ip.startswith("169.254."):
                continue
            if any(iface.startswith(p) for p in ("docker", "virbr", "br-", "veth", "tun", "tap", "Meta")):
                continue
            if ip.startswith("192.168.") or ip.startswith("10."):
                return ip
            candidates.append(ip)
        if candidates:
            return candidates[0]
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.1.1", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def ensure_self_signed_cert(certs_dir: Path, lan_ip: str) -> Tuple[Path, Path]:
    """Generate a self-signed TLS cert with LAN IP SAN if missing (required for mobile camera/WebXR)."""
    certs_dir.mkdir(parents=True, exist_ok=True)
    cert_path = certs_dir / "cert.pem"
    key_path = certs_dir / "key.pem"
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path

    san = f"IP:{lan_ip},IP:127.0.0.1,DNS:localhost"
    cmd = [
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-days",
        "365",
        "-subj",
        f"/CN={lan_ip}",
        "-addext",
        f"subjectAltName={san}",
    ]
    print(f"[Server] Generating self-signed TLS cert for SAN={san} ...")
    subprocess.run(cmd, check=True)
    return cert_path, key_path


def parse_ingest_packet(data: bytes) -> Tuple[Dict, bytes]:
    """Parse `[uint32_be header_len][JSON header][JPEG bytes]`."""
    if len(data) < 4:
        raise ValueError("Packet too short")
    (hdr_len,) = struct.unpack(">I", data[:4])
    if hdr_len <= 0 or 4 + hdr_len > len(data):
        raise ValueError(f"Invalid header length: {hdr_len} for packet size {len(data)}")
    hdr_raw = data[4 : 4 + hdr_len].decode("utf-8")
    header = json.loads(hdr_raw)
    jpeg_bytes = data[4 + hdr_len :]
    if len(jpeg_bytes) < 64:
        raise ValueError("JPEG payload too small")
    return header, jpeg_bytes


def build_app(args: argparse.Namespace, lan_ip: str) -> FastAPI:
    engine_holder: Dict[str, StreamingReconstructor] = {}
    viewers: Dict[WebSocket, Dict] = {}
    latest_preview: Dict[str, bytes] = {}
    preview_ts: Dict[str, float] = {"desktop": 0.0, "mobile": 0.0}
    ingest_queue: asyncio.Queue = asyncio.Queue(maxsize=2)
    worker_task_holder: Dict[str, Optional[asyncio.Task]] = {"task": None}

    refine_state: Dict = {
        "status": "idle",
        "session_id": "",
        "stage": "",
        "elapsed_sec": 0.0,
        "glb_url": None,
        "dollhouse_url": None,
        "compare_url": None,
        "error": None,
        "report": None,
    }
    refine_task_holder: Dict[str, Optional[asyncio.Task]] = {"task": None}

    def enqueue_viewer(entry: Dict, payload: bytes) -> None:
        q: asyncio.Queue = entry["queue"]
        while q.full():
            try:
                q.get_nowait()
                q.task_done()
            except asyncio.QueueEmpty:
                break
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    def dispatch_preview(tier: str, payload: bytes) -> None:
        latest_preview[tier] = payload
        for entry in list(viewers.values()):
            if entry["tier"] == tier:
                enqueue_viewer(entry, payload)

    async def viewer_sender(ws: WebSocket, entry: Dict) -> None:
        q: asyncio.Queue = entry["queue"]
        try:
            while True:
                payload = await q.get()
                try:
                    await asyncio.wait_for(ws.send_bytes(payload), timeout=VIEWER_SEND_TIMEOUT)
                finally:
                    q.task_done()
        except asyncio.CancelledError:
            pass
        except Exception:
            try:
                await ws.close()
            except Exception:
                pass
            viewers.pop(ws, None)

    async def send_ingest_json_safe(ws: WebSocket, obj: Dict) -> None:
        try:
            await asyncio.wait_for(ws.send_json(obj), timeout=1.5)
        except Exception:
            pass

    async def gpu_worker() -> None:
        engine = engine_holder["engine"]
        while True:
            ws_sender, header, jpeg_bytes = await ingest_queue.get()
            try:
                if refine_state["status"] == "running":
                    asyncio.create_task(
                        send_ingest_json_safe(ws_sender, {"type": "dropped", "reason": "refining"})
                    )
                    continue

                pose_list = header.get("pose")
                K_list = header.get("K")
                pose_conv = str(header.get("pose_convention", "none"))
                ts = float(header.get("timestamp", 0.0))
                depth_anchors = header.get("depth_anchors")

                pose_arr = np.asarray(pose_list, dtype=np.float64) if pose_list is not None else None
                K_arr = np.asarray(K_list, dtype=np.float64) if K_list is not None else None

                stats = await asyncio.to_thread(
                    engine.ingest_frame,
                    jpeg_bytes,
                    pose_arr,
                    K_arr,
                    pose_conv,
                    ts,
                    depth_anchors,
                )
                asyncio.create_task(send_ingest_json_safe(ws_sender, {"type": "ack", **stats}))

                if viewers and stats.get("status") == "integrated":
                    total = int(stats.get("total_frames", 0))
                    now = time.monotonic()
                    has_desktop = any(v["tier"] == "desktop" for v in viewers.values())
                    has_mobile = any(v["tier"] == "mobile" for v in viewers.values())
                    need_desktop = has_desktop and (
                        total == 2 or (now - preview_ts["desktop"]) >= DESKTOP_PREVIEW_INTERVAL
                    )
                    need_mobile = has_mobile and (
                        total == 2 or (now - preview_ts["mobile"]) >= MOBILE_PREVIEW_INTERVAL
                    )
                    if need_desktop or need_mobile:
                        desktop_pkt, mobile_pkt = await asyncio.to_thread(
                            engine.get_preview_binaries,
                            DESKTOP_PREVIEW_MAX,
                            MOBILE_PREVIEW_MAX,
                        )
                        if need_desktop:
                            preview_ts["desktop"] = now
                            dispatch_preview("desktop", desktop_pkt)
                        if need_mobile:
                            preview_ts["mobile"] = now
                            dispatch_preview("mobile", mobile_pkt)
            except Exception as exc:
                asyncio.create_task(
                    send_ingest_json_safe(ws_sender, {"type": "error", "message": str(exc)})
                )
                print(f"[Ingest Error] {exc}")
            finally:
                ingest_queue.task_done()

    async def run_refine_job(session_dir: Path, session_id: str) -> None:
        t0 = time.monotonic()
        out_dir = session_dir / "v9_refined"
        cmd = [
            sys.executable,
            "-u",
            str(REFINE_SCRIPT),
            "--session-dir",
            str(session_dir),
            "--output-dir",
            str(out_dir),
            "--model-name",
            "auto",
        ]
        tail_lines: List[str] = []
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(ROOT_DIR),
            )
            assert proc.stdout is not None
            while True:
                line_b = await proc.stdout.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if line:
                    tail_lines.append(line)
                    if len(tail_lines) > 25:
                        tail_lines.pop(0)
                    m = _STAGE_RE.search(line)
                    if m:
                        refine_state["stage"] = m.group(1)[:90]
                    elif line.startswith("[AutoVRAM]") or line.startswith("[Level-v9]") or line.startswith("[ScaleLock]"):
                        refine_state["stage"] = line[:90]
                refine_state["elapsed_sec"] = round(time.monotonic() - t0, 1)

            rc = await proc.wait()
            refine_state["elapsed_sec"] = round(time.monotonic() - t0, 1)
            if rc != 0:
                refine_state["status"] = "error"
                refine_state["error"] = f"Exit {rc}: " + (tail_lines[-1] if tail_lines else "unknown error")
                return

            rep_path = out_dir / "v9_report.json"
            rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
            refine_state["status"] = "done"
            refine_state["stage"] = "精修完成！"
            refine_state["report"] = rep
            refine_state["glb_url"] = f"/outputs/{session_id}/v9_refined/mesh/mesh_textured.glb"
            refine_state["dollhouse_url"] = f"/outputs/{session_id}/v9_refined/dollhouse_verify.png"
            refine_state["compare_url"] = f"/outputs/{session_id}/v9_refined/compare_live_vs_v9.png"
        except Exception as exc:
            refine_state["status"] = "error"
            refine_state["error"] = str(exc)
            refine_state["elapsed_sec"] = round(time.monotonic() - t0, 1)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        engine_holder["engine"] = StreamingReconstructor(
            model_name=args.model,
            process_res=args.process_res,
            voxel_size=args.voxel_size,
            depth_trunc=args.depth_trunc,
            window_size=args.window_size,
            out_root=OUT_ROOT,
        )
        worker_task_holder["task"] = asyncio.create_task(gpu_worker())
        yield
        task = worker_task_holder.get("task")
        if task is not None:
            task.cancel()
        rtask = refine_task_holder.get("task")
        if rtask is not None and not rtask.done():
            rtask.cancel()
        for entry in list(viewers.values()):
            entry["task"].cancel()

    app = FastAPI(title="Spatial Scanner Live Server (v9)", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        if not WEB_INDEX.exists():
            raise HTTPException(status_code=404, detail="web/index.html missing")
        return HTMLResponse(WEB_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/status")
    async def status():
        data = engine_holder["engine"].get_status()
        data["lan_ip"] = lan_ip
        data["port"] = args.port
        data["ssl"] = not args.no_ssl
        data["viewer_clients"] = len(viewers)
        data["desktop_viewers"] = sum(1 for v in viewers.values() if v["tier"] == "desktop")
        data["mobile_viewers"] = sum(1 for v in viewers.values() if v["tier"] == "mobile")
        data["refine_status"] = refine_state["status"]
        return JSONResponse(data)

    @app.post("/api/session/reset")
    async def reset_session():
        while not ingest_queue.empty():
            try:
                ingest_queue.get_nowait()
                ingest_queue.task_done()
            except asyncio.QueueEmpty:
                break
        res = await asyncio.to_thread(engine_holder["engine"].reset_session)
        preview_ts["desktop"] = 0.0
        preview_ts["mobile"] = 0.0
        desktop_pkt, mobile_pkt = await asyncio.to_thread(
            engine_holder["engine"].get_preview_binaries,
            DESKTOP_PREVIEW_MAX,
            MOBILE_PREVIEW_MAX,
        )
        dispatch_preview("desktop", desktop_pkt)
        dispatch_preview("mobile", mobile_pkt)
        return JSONResponse(res)

    @app.post("/api/session/finish")
    async def finish_session():
        await ingest_queue.join()
        try:
            res = await asyncio.to_thread(engine_holder["engine"].finish_session, 180000)
            desktop_pkt, mobile_pkt = await asyncio.to_thread(
                engine_holder["engine"].get_preview_binaries,
                DESKTOP_PREVIEW_MAX,
                MOBILE_PREVIEW_MAX,
            )
            dispatch_preview("desktop", desktop_pkt)
            dispatch_preview("mobile", mobile_pkt)
            return JSONResponse(res)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/session/refine")
    async def start_refine():
        if refine_state["status"] == "running":
            raise HTTPException(status_code=409, detail="Refinement job already running")
        while not ingest_queue.empty():
            try:
                ingest_queue.get_nowait()
                ingest_queue.task_done()
            except asyncio.QueueEmpty:
                break

        engine = engine_holder["engine"]
        st = engine.get_status()
        if st["total_frames"] < 10:
            raise HTTPException(status_code=400, detail=f"Need at least 10 frames for v9 refine (got {st['total_frames']})")

        session_dir = await asyncio.to_thread(engine.save_snapshot_for_refine)
        await asyncio.to_thread(engine.release_gpu)

        session_id = st["session_id"]
        refine_state.update(
            {
                "status": "running",
                "session_id": session_id,
                "stage": "[0/6] 正在释放显存并启动 v9 精修…",
                "elapsed_sec": 0.0,
                "glb_url": None,
                "dollhouse_url": None,
                "compare_url": None,
                "error": None,
                "report": None,
            }
        )
        refine_task_holder["task"] = asyncio.create_task(run_refine_job(session_dir, session_id))
        return JSONResponse(refine_state)

    @app.get("/api/session/refine/status")
    async def get_refine_status():
        return JSONResponse(refine_state)

    @app.get("/outputs/{subpath:path}")
    async def serve_output(subpath: str):
        root_resolved = OUT_ROOT.resolve()
        target = (root_resolved / subpath).resolve()
        if not str(target).startswith(str(root_resolved)) or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(str(target))

    @app.websocket("/ws/viewer")
    async def ws_viewer(ws: WebSocket):
        tier_param = (ws.query_params.get("tier") or "desktop").lower().strip()
        tier = "mobile" if tier_param == "mobile" else "desktop"
        await ws.accept()
        entry: Dict = {"tier": tier, "queue": asyncio.Queue(maxsize=1), "task": None}
        entry["task"] = asyncio.create_task(viewer_sender(ws, entry))
        viewers[ws] = entry
        try:
            if tier in latest_preview:
                enqueue_viewer(entry, latest_preview[tier])
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("text") == "ping":
                    try:
                        await asyncio.wait_for(ws.send_json({"type": "pong"}), timeout=1.5)
                    except Exception:
                        break
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            viewers.pop(ws, None)
            if entry["task"] is not None:
                entry["task"].cancel()

    @app.websocket("/ws/ingest")
    async def ws_ingest(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if "text" in msg and msg["text"] is not None:
                    if msg["text"] == "ping":
                        asyncio.create_task(send_ingest_json_safe(ws, {"type": "pong"}))
                    continue
                data = msg.get("bytes")
                if not data:
                    continue
                try:
                    header, jpeg_bytes = parse_ingest_packet(data)
                except Exception as exc:
                    asyncio.create_task(
                        send_ingest_json_safe(ws, {"type": "error", "message": f"Bad packet: {exc}"})
                    )
                    continue

                if ingest_queue.full():
                    try:
                        dropped_ws, _, _ = ingest_queue.get_nowait()
                        ingest_queue.task_done()
                        asyncio.create_task(
                            send_ingest_json_safe(dropped_ws, {"type": "dropped", "reason": "queue_full"})
                        )
                    except asyncio.QueueEmpty:
                        pass
                await ingest_queue.put((ws, header, jpeg_bytes))
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            print(f"[WS Ingest Closed] {exc}")

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time 3D reconstruction streaming server (v9)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8443)
    p.add_argument("--model", default="depth-anything/da3-base")
    p.add_argument("--process-res", type=int, default=392)
    p.add_argument("--voxel-size", type=float, default=0.025)
    p.add_argument("--depth-trunc", type=float, default=5.0)
    p.add_argument("--window-size", type=int, default=4)
    p.add_argument("--no-ssl", action="store_true", help="Disable HTTPS/WSS self-signed TLS")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    lan_ip = detect_lan_ip()
    app = build_app(args, lan_ip)

    ssl_kwargs = {}
    scheme = "http"
    if not args.no_ssl:
        cert_path, key_path = ensure_self_signed_cert(CERTS_DIR, lan_ip)
        ssl_kwargs = {"ssl_certfile": str(cert_path), "ssl_keyfile": str(key_path)}
        scheme = "https"

    print(f"[Server] Open on PC or Phone: {scheme}://{lan_ip}:{args.port}/")
    print(f"[Server] Localhost URL:       {scheme}://127.0.0.1:{args.port}/")
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        ws_ping_interval=30,
        ws_ping_timeout=60,
        ws_max_size=32 * 1024 * 1024,
        **ssl_kwargs,
    )


if __name__ == "__main__":
    main()
