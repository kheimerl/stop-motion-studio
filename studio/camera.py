"""The one camera, shared by everyone looking at it.

ffmpeg runs only while somebody is watching, so other programs can use the
camera the rest of the time.
"""
import glob
import subprocess
import threading
import time

import cv2
import numpy as np

SIZE = (1280, 720)


def _standard_tables():
    """The JPEG Huffman tables that webcams are allowed to leave out."""
    data = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    out, i = b"", 2
    while data[i + 1] != 0xDA:
        n = 2 + int.from_bytes(data[i + 2:i + 4], "big")
        if data[i + 1] == 0xC4:
            out += data[i:i + n]
        i += n
    return out


_TABLES = _standard_tables()


def complete_jpeg(data):
    sos = data.find(b"\xff\xda")
    if sos > 0 and b"\xff\xc4" not in data[:sos]:
        return data[:sos] + _TABLES + data[sos:]
    return data


class Camera:
    LINGER = 2.0  # seconds to keep the camera open after the last viewer leaves

    def __init__(self, device=None):
        self.device = device
        self.status = "off"  # off, starting, ok, missing, busy
        self._cond = threading.Condition()
        self._frame, self._seq = None, 0
        self._viewers, self._left = 0, 0.0
        threading.Thread(target=self._run, daemon=True).start()

    # -- used by the server
    def frames(self):
        """Endless live pictures. Yields None now and then while there are none."""
        with self._cond:
            self._viewers += 1
            self._cond.notify_all()
        try:
            seq = 0
            while True:
                with self._cond:
                    fresh = self._cond.wait_for(lambda: self._seq > seq, 1.0)
                    seq, frame = self._seq, self._frame
                yield frame if fresh else None
        finally:
            with self._cond:
                self._viewers -= 1
                self._left = time.monotonic()

    def snap(self, empty=False):
        """A picture taken after this call began, or None."""
        with self._cond:
            self._viewers += 1
            self._cond.notify_all()
            seq = self._seq + 1  # the next one may already have been on its way
            ok = self._cond.wait_for(lambda: self._seq > seq, 6.0)
            self._viewers -= 1
            self._left = time.monotonic()
            return self._frame if ok else None

    # -- the camera thread
    def _wanted(self):
        return self._viewers > 0 or time.monotonic() - self._left < self.LINGER

    def _publish(self, jpeg):
        with self._cond:
            self._frame, self.status = jpeg, "ok"
            self._seq += 1
            self._cond.notify_all()

    def _run(self):
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._viewers > 0)
                if self.status != "busy":
                    self.status = "starting"
            self._watch()
            if self._viewers:
                time.sleep(1.5)  # unplugged or in use: try again shortly
            else:
                self.status = "off"

    def _find(self):
        if self.device:
            return self.device
        found = sorted(glob.glob("/dev/v4l/by-id/*HUE*-video-index0"))
        return found[0] if found else None

    def _watch(self):
        device = self._find()
        if not device:
            self.status = "missing"
            return
        proc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-f", "v4l2", "-input_format", "mjpeg", "-video_size", "%dx%d" % SIZE,
             "-i", device, "-c", "copy", "-f", "mjpeg", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        # A stuck camera would block read() forever, so give it a deadline.
        seen = [time.monotonic()]

        def watchdog():
            while proc.poll() is None:
                if time.monotonic() - seen[0] > 6 or not self._wanted():
                    proc.kill()
                time.sleep(0.3)
        threading.Thread(target=watchdog, daemon=True).start()
        buf, got = b"", False
        try:
            while self._wanted():
                chunk = proc.stdout.read(65536)
                if not chunk:
                    break
                buf += chunk
                while True:
                    start = buf.find(b"\xff\xd8")
                    end = buf.find(b"\xff\xd9", start + 2) if start >= 0 else -1
                    if end < 0:
                        break
                    self._publish(complete_jpeg(buf[start:end + 2]))
                    buf, got = buf[end + 2:], True
                    seen[0] = time.monotonic()
                if len(buf) > 8_000_000:
                    buf = b""
        finally:
            proc.kill()
            proc.wait()
            if self._wanted():
                self.status = "missing" if got else "busy"


class FakeCamera(Camera):
    """A pretend stage: a toy that walks a step per picture, and a wobbly tripod."""

    def __init__(self, seed=0):
        self._rng = np.random.default_rng(seed)
        self._step, self._empty = 0, False
        self._bump = (0.0, 0.0, 0.0)
        w, h = SIZE
        img = np.full((h, w, 3), (84, 176, 74), np.uint8)
        img[:110] = (150, 190, 215)  # a bookshelf behind the paper
        img[-70:] = (90, 130, 170)
        for x in range(0, w, 46):
            color = tuple(int(c) for c in self._rng.integers(30, 230, 3))
            cv2.rectangle(img, (x, 12 + x % 37), (x + 34, 100), color, -1)
            cv2.circle(img, (x + 9, h - 30 + x % 23), 6, color, -1)
        for y in range(120, h - 80, 60):
            for x in (12, w - 40):
                cv2.rectangle(img, (x, y), (x + 26, y + 30), (60, 60, 200), -1)
        self._stage = img
        super().__init__()

    def _picture(self):
        img = self._stage.copy()
        if not self._empty:
            x, y = 330 + 30 * self._step, 400 + (8 if self._step % 2 else 0)
            cv2.ellipse(img, (x, y + 118), (95, 16), 0, 0, 360, (62, 132, 55), -1)
            cv2.rectangle(img, (x - 60, y - 20), (x + 60, y + 110), (40, 60, 220), -1)
            cv2.circle(img, (x, y - 70), 62, (90, 200, 250), -1)
            for dx in (-22, 22):
                cv2.circle(img, (x + dx, y - 80), 9, (20, 20, 20), -1)
            cv2.ellipse(img, (x, y - 56), (26, 16), 0, 0, 180, (20, 20, 20), 5)
        dx, dy, deg = self._bump
        m = cv2.getRotationMatrix2D((SIZE[0] / 2, SIZE[1] / 2), deg, 1)
        m[:, 2] += (dx, dy)
        img = cv2.warpAffine(img, m, SIZE, borderMode=cv2.BORDER_REPLICATE)
        img = np.clip(img + self._rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
        return cv2.imencode(".jpg", img)[1].tobytes()

    def snap(self, empty=False):
        self._empty = empty
        jpeg = self._picture()
        self._empty = False
        if not empty:
            self._step += 1
        r = self._rng
        self._bump = (r.uniform(-14, 14), r.uniform(-9, 9), r.uniform(-0.5, 0.5))
        return jpeg

    def _watch(self):
        while self._wanted():
            self._publish(self._picture())
            time.sleep(0.1)
