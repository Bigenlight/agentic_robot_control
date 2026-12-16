"""Optional MP4 recording of an episode (for people watching, never shown to the agent).

The physics loop calls `maybe_capture(data, busy)` every control tick (under the runtime lock). At `fps` frames per
SIM second it copies the state vectors into a queue; a dedicated thread (which owns its own GL context) rebuilds
the kinematics, renders a free camera framed on the workspace (the same view the viewer opens with), draws a
caption bar and pipes the frame to ffmpeg.

`idle_hold_s`: how much footage to keep after the arm stops (None = everything, i.e. true time including the
agent's thinking pauses; a number = cut idle stretches down to that many seconds, for compact videos).
"""
from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import threading
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger("arc.recorder")


class VideoRecorder:
    def __init__(self, model: mujoco.MjModel, path: str | Path, *, lookat_world: np.ndarray, fps: int = 25,
                 width: int = 960, height: int = 540, idle_hold_s: float | None = None, title: str = "",
                 distance: float = 1.1, azimuth: float = 180.0, elevation: float = -30.0):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found: cannot record video")
        self.model = model
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.dt = 1.0 / self.fps
        self.width = min(int(width), int(model.vis.global_.offwidth)) // 2 * 2
        self.height = min(int(height), int(model.vis.global_.offheight)) // 2 * 2
        self.idle_hold_s = idle_hold_s
        self.title = title
        self.caption = ""
        self.n_frames = 0
        self._next_t = 0.0
        self._last_t = -1.0
        self._idle_since: float | None = None
        self._extra_hold_s = 0.0
        self._q: queue.Queue = queue.Queue(maxsize=240)
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._cam.lookat[:] = np.asarray(lookat_world, float)
        self._cam.distance, self._cam.azimuth, self._cam.elevation = distance, azimuth, elevation
        self._opt = mujoco.MjvOption()
        self._opt.geomgroup[:] = 0
        self._opt.geomgroup[:3] = 1          # what the agent's cameras show (no collision-only geoms)
        self._opt.sitegroup[:] = 0
        self._ready = threading.Event()      # set once the GL context exists (or could not be created)
        self._thread = threading.Thread(target=self._loop, name="arc-recorder", daemon=True)
        self._thread.start()

    def wait_ready(self, timeout_s: float = 20.0) -> None:
        """Block until the recorder's GL context exists. With a viewer the contexts are GLFW windows, and GLFW must not
        be initialised from two threads at once (the process aborts), so the server creates them one after another."""
        if not self._ready.wait(timeout_s):
            log.warning("the recorder's GL context is not ready after %.0f s", timeout_s)

    # ---------------------------------------------------------------- physics-loop side (cheap)
    def maybe_capture(self, d: mujoco.MjData, busy: bool) -> None:
        t = float(d.time)
        if t < self._last_t:                 # scene reset: time restarts
            self._next_t = t
            self._idle_since = None
        self._last_t = t
        if t + 1e-9 < self._next_t:
            return
        self._next_t += self.dt
        if self._next_t < t:                 # fell behind (should not happen): resync
            self._next_t = t + self.dt
        if busy:
            self._idle_since = None
        else:
            if self._idle_since is None:
                self._idle_since = t
            if self.idle_hold_s is not None and t - self._idle_since > self.idle_hold_s + self._extra_hold_s:
                return
        item = (t, d.qpos.copy(), d.mocap_pos.copy() if self.model.nmocap else None,
                d.mocap_quat.copy() if self.model.nmocap else None, self.caption)
        try:
            self._q.put(item, timeout=5.0)   # blocks physics briefly rather than dropping frames
        except queue.Full:
            log.warning("recorder queue full: frame dropped")

    def set_caption(self, text: str, hold_s: float = 0.0) -> None:
        """New caption; restarts the idle-footage window so every caption is on screen for a moment
        (`hold_s` extra seconds, e.g. for the judge's verdict at the end)."""
        self.caption = " ".join(str(text).split())[:150]
        self._idle_since = None
        self._extra_hold_s = float(hold_s)

    # ---------------------------------------------------------------- writer thread
    def _loop(self) -> None:
        w, h = self.width, self.height
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
               "-preset", "veryfast", "-movflags", "+faststart", str(self.path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            renderer = mujoco.Renderer(self.model, h, w)
        finally:
            self._ready.set()
        data = mujoco.MjData(self.model)
        try:
            font = ImageFont.load_default(size=max(14, h // 30))
            small = ImageFont.load_default(size=max(12, h // 40))
        except TypeError:  # very old Pillow
            font = small = ImageFont.load_default()
        bar = max(28, h // 14)
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                t, qpos, mpos, mquat, caption = item
                data.qpos[:] = qpos
                if mpos is not None:
                    data.mocap_pos[:] = mpos
                    data.mocap_quat[:] = mquat
                mujoco.mj_forward(self.model, data)
                renderer.update_scene(data, camera=self._cam, scene_option=self._opt)
                img = Image.fromarray(renderer.render())
                dr = ImageDraw.Draw(img, "RGBA")
                dr.rectangle([0, 0, w, bar], fill=(0, 0, 0, 160))
                dr.text((10, bar // 2), self.title, font=small, fill=(200, 200, 200, 255), anchor="lm")
                dr.text((w - 10, bar // 2), f"sim {t:6.1f} s", font=small, fill=(200, 200, 200, 255), anchor="rm")
                if caption:
                    dr.rectangle([0, h - bar, w, h], fill=(0, 0, 0, 160))
                    dr.text((10, h - bar // 2), caption, font=font, fill=(255, 255, 255, 255), anchor="lm")
                try:
                    proc.stdin.write(np.asarray(img, np.uint8).tobytes())
                except BrokenPipeError:
                    log.error("ffmpeg exited early; recording stopped")
                    break
                self.n_frames += 1
        finally:
            try:
                renderer.close()
            except Exception:
                pass
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.wait(timeout=60)

    def close(self, timeout: float = 120.0) -> None:
        self._q.put(None)
        self._thread.join(timeout)
        log.info("video: %s (%d frames, %.1f s)", self.path, self.n_frames, self.n_frames / self.fps)
