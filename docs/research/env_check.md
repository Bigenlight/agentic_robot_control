# Environment check (de-risking) — 2026-12-15

Machine: Linux, RTX 3060 (driver 595.99), `DISPLAY=:1` (GNOME/mutter X11), system Python 3.12.3.

## 1. Environment (uv, reproducible)
`/home/theo_lab/Downloads/agentic_robot_control/pyproject.toml` + `uv.lock` + `.venv` (Python 3.12). Created with
`uv venv --python 3.12 .venv && uv add mujoco numpy pillow mcp pyyaml`; recreate with `uv sync`.
Run things with `.venv/bin/python` (or `uv run`).

| package | version |
|---|---|
| mujoco | 4.1.0 |
| numpy | 2.5.5 |
| pillow | 13.0.0 |
| mcp | **2.3.0** (major-version 2; API differs from v1, see section 4) |
| pyyaml | 6.0.5 |
| glfw / pyopengl (mujoco deps) | 2.11.1 / 4.0.0 |
| uvicorn, pydantic (mcp deps) | 0.57.0 / 2.14.4 |

Not needed: no HTTP framework (stdlib is enough, section 3). `.venv` must be in `.gitignore` (uv writes one inside `.venv` itself; the repo `.gitignore` was left untouched).

## 2. Viewer + offscreen Renderer in one process

Results (640x480 RGB, physics 500 Hz real-time paced, `launch_passive` window on :1 confirmed via `xwininfo`: "MuJoCo : MuJoCo Model" 1080x960):

| config | result |
|---|---|
| `MUJOCO_GL` unset (default) / `glfw` | **Works.** Renderer created in a *different thread* than viewer/physics OK; or in main thread OK. RGB+depth. |
| `MUJOCO_GL=egl`, Renderer created **after** `launch_passive` | **Fails/hangs** ("Failed to make the EGL context current" in other thread; hang in main thread). |
| `MUJOCO_GL=egl`, Renderer created **before** `launch_passive`, used only from that same thread | Works. |
| `MUJOCO_GL=egl` headless (no DISPLAY, no viewer) | Works (NVIDIA EGL), ~0.8 ms/frame. |

**Recommendation: default glfw (leave `MUJOCO_GL` unset or `glfw`) when a viewer is present.** EGL is only a fallback for headless mode (`--no-viewer`).

Latency (glfw, RTX 3060): render 640x480 RGB ~0.6-1.8 ms; RGB + separate depth pass ~1.7 ms in total while physics thread + viewer are running. Max spikes ~15 ms (first frame / lock contention). Physics real-time factor 0.99-1.00 with sleep pacing (`sleep(timestep*n - elapsed)`), viewer sync every step or every N steps both fine.

Threading findings
- Viewer: `launch_passive` returns immediately, viewer's render loop runs in its own internal thread; the calling thread can be main or not. We ran it from the main thread.
- Renderer (glfw backend) can live in any thread, but **all calls on one Renderer must come from the one thread that created it** (GL context is thread-bound; keep it that way, or serialize via one "render worker"). Do NOT share one Renderer across threads without a queue.
- It does NOT need to be the physics thread. Pattern A (verified): physics thread steps under `with v.lock():`; request thread owns the Renderer and renders under `with v.lock():` so `d` is not mutated mid-render. Pattern B (also verified): main/physics thread owns Renderer and serves a `queue.Queue` of render requests between steps (no cross-thread GL; recommended if you want egl-safe code).
- `viewer.lock()` is a mutex over `d`: hold it for every `mj_step`, any write to `d`/`m`, and any `update_scene(d)`. `viewer.sync()` copies `d` to the viewer's scene (call from physics loop after stepping; every ~8 steps is plenty at 60 Hz display); it also applies user perturbations/GUI changes. Without `sync()` the window freezes.
- Depth: `r.enable_depth_rendering(); r.update_scene(d, camera=...); depth=r.render(); r.disable_depth_rendering()` gives float32 metres (far plane = clip value, ~68 m with default; mask `depth>=far`). Segmentation similarly available. Use `Renderer(m, height, width)` (height first!). Max size bounded by `<visual><global offwidth= offheight=>` (default 640x480 -> set larger in MJCF if more is wanted).

### Working pattern
```python
import os, threading, time
# os.environ.setdefault("MUJOCO_GL","glfw")  # optional; MUST be set before `import mujoco` if you set it
import mujoco, mujoco.viewer, numpy as np

m = mujoco.MjModel.from_xml_path("scene.xml"); d = mujoco.MjData(m)
with mujoco.viewer.launch_passive(m, d) as v:
    renderer = mujoco.Renderer(m, 480, 640)          # (height, width)
    def render(cam="front", depth=False):
        with v.lock():
            renderer.update_scene(d, camera=cam); rgb = renderer.render().copy()
            dep = None
            if depth:
                renderer.enable_depth_rendering(); renderer.update_scene(d, camera=cam)
                dep = renderer.render().copy(); renderer.disable_depth_rendering()
        return rgb, dep
    t0 = time.perf_counter(); n = 0
    while v.is_running():                              # False once window closed
        with v.lock():
            apply_controls(d); mujoco.mj_step(m, d)
        n += 1
        if n % 8 == 0: v.sync()
        slack = m.opt.timestep * n - (time.perf_counter() - t0)
        if slack > 0: time.sleep(slack)
    renderer.close()
os._exit(0)   # see gotcha 1
```
If requests arrive on other threads, use Pattern B: the loop above also drains a `queue.Queue` of `(Event, result_box)` items, calling `render()` itself, and the request thread blocks on the Event. Verified: ~1.8 ms median round trip, RTF 1.00. (Pattern A with Renderer created inside the request thread, with the physics loop in main, was also verified at 0.6 ms median.)

## 3. IPC: sim server <-> agent tools
Measured on localhost, 640x480 PNG payload ~920 KB (base64 inside JSON ~1.2 MB):

| transport | small call | with 640x480 PNG |
|---|---|---|
| Unix socket, JSON lines, persistent conn | 0.02 ms | 3.4 ms |
| Unix socket, new conn per call | 0.18 ms | - |
| stdlib `ThreadingHTTPServer`, keep-alive | 0.11 ms (**41 ms without fix**) | 2.6 ms |
| stdlib HTTP, new conn per call | 0.4 ms | - |

All negligible next to render time and the physics step. **Recommend local HTTP (stdlib `http.server.ThreadingHTTPServer` on 127.0.0.1, JSON POST)**: curl-debuggable, trivially usable from CLI client, MCP server and tests, no framing code; bind a fixed port (e.g. 8765) and return images as base64 PNG in JSON (or `GET /image.png`). Unix socket is faster but not debuggable with curl; both would be fine.
Gotcha: stdlib HTTP/1.1 keep-alive has a 41 ms delayed-ACK stall (Nagle) because headers and body are sent as two writes. Fix: in handler set `wbufsize = 65536` and `self.wfile.flush()` after writing the body (measured 41 -> 0.11 ms), or always send `Content-Length` and use a new connection per call. ThreadingHTTPServer handler threads must not touch GL/mj data directly: enqueue onto the sim thread (Pattern B) or take `v.lock()` (Pattern A).
Handlers should push motion commands onto a queue / trajectory that the physics loop consumes (so motion is visible in the live viewer, paced in real time), and block on an Event/Future until the motion completes if the tool is synchronous.

## 4. MCP stdio server returning images — **mcp 2.x API**
`pip install mcp` now gives 2.3.0, where `mcp.server.fastmcp` raises ModuleNotFoundError ("FastMCP renamed to MCPServer"). Verified with a real stdio client (`mcp.client.stdio.stdio_client` + `ClientSession`):
```python
from mcp.server.mcpserver import MCPServer, Image
mcp = MCPServer("robot")

@mcp.tool()
def snap(camera: str = "front") -> Image:                    # single image
    return Image(data=png_bytes, format="png")               # -> ImageContent(mime image/png, base64)

@mcp.tool()
def snap_text() -> list:                                     # text + image together
    return ["caption", Image(data=png_bytes, format="png")]

if __name__ == "__main__":
    mcp.run()                                                # stdio is the default transport
```
Client sees `content=[text, image/png]`. Encode with `PIL.Image.fromarray(rgb).save(buf,"PNG")`. If you prefer the v1 API (`from mcp.server.fastmcp import FastMCP, Image`, same decorator pattern), pin `mcp<2` in pyproject; not tested here. Keep stdout clean in stdio servers (log to stderr). Client-side import is unchanged: `from mcp import ClientSession, StdioServerParameters`; `from mcp.client.stdio import stdio_client`. Note: depth images should be returned as a normalized 8-bit PNG (colormapped) and/or as numeric stats text, since image content is PNG/JPEG only.

## 5. Gotchas
1. **Segfault at interpreter exit when `launch_passive` was used** (exit code 139, "dumped core") — even with a bare viewer and no Renderer, glfw and egl alike, output otherwise correct. Harmless but noisy; `os._exit(0)` after printing/flush (and after `v.close()`/leaving the `with`) gives rc 0. For a server, do cleanup explicitly then `os._exit(0)`.
2. Closing the window makes `v.is_running()` False; the physics loop must check it and exit (or the server decides to keep running headless: then stop calling `v.sync()`/`v.lock()` after close and keep a separate Renderer working; untested). Using the viewer's own `with` block exit calls `close()`.
3. `MUJOCO_GL` must be set before `import mujoco` (it is read at import of `mujoco.gl_context`); only affects `mujoco.Renderer`, not the viewer (viewer always uses glfw/GLX on :1).
4. EGL + viewer is fragile (section 2). On NVIDIA EGL picks the GPU by default; `MUJOCO_EGL_DEVICE_ID=0` selects a device if several. Mesa EGL libs (`libEGL_mesa`) also exist; `egl` headless worked on NVIDIA.
5. `Renderer(model, height, width)`: height first. Image size > offscreen buffer (default 640x480 in MJCF `<visual><global offwidth offheight>`) raises ValueError.
6. Renderer output buffers may be reused: `.copy()` the array if kept past the next `render()`.
7. mujoco 4.1.0 / mcp 2.3.0 are very new: lock versions via `uv.lock`; mcp 2.x breaks v1 imports/tutorials found online.
8. Rendering takes `v.lock()`; do not call `v.sync()` while holding it from the same thread in a way that blocks (we call sync outside the lock). Keep lock hold times short (~ms) so the viewer stays smooth.
9. `xdotool` not installed (used `xwininfo -root -tree` to confirm the window). Viewer pops up on :1 ~1 s after launch.
10. Scripts used for these tests are in `/tmp/claude-1002/s/812225302641/scratchpad/` (t1..t6.py, ipc.py, ipc2.py, mcp_srv.py, mcp_cli.py), not in the repo.
