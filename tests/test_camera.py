"""The webcam code, with a stand-in ffmpeg so no camera is needed."""
import os
import shutil
import time

import cv2
import numpy as np

from studio.camera import Camera


def wait_for(check, seconds=8):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.05)
    return False


def fake_ffmpeg(tmp_path, monkeypatch, body):
    exe = tmp_path / "ffmpeg"
    exe.write_text(f"#!/bin/sh\necho $$ >> {tmp_path}/pids\n{body}\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")


def test_pictures_arrive_and_the_camera_is_let_go(tmp_path, monkeypatch):
    real = shutil.which("ffmpeg")
    fake_ffmpeg(tmp_path, monkeypatch,
                f"exec {real} -loglevel error -re -f lavfi -i testsrc=s=1280x720:r=30 -c:v mjpeg -f mjpeg -")
    cam = Camera("/dev/pretend")
    assert cam.status == "off"
    live = cam.frames()
    while (frame := next(live)) is None:
        pass
    assert cv2.imdecode(np.frombuffer(frame, np.uint8), 1).shape == (720, 1280, 3)
    a = cam.snap()
    assert a and a != cam.snap()  # always a new picture, never a stale one
    assert cam.status == "ok"
    live.close()
    assert wait_for(lambda: cam.status == "off")
    pid = int((tmp_path / "pids").read_text().split()[-1])
    assert not os.path.exists(f"/proc/{pid}")


def test_a_camera_in_use_is_reported_then_recovers(tmp_path, monkeypatch):
    fake_ffmpeg(tmp_path, monkeypatch, "exit 1")
    cam = Camera("/dev/pretend")
    live = cam.frames()
    next(live)
    assert wait_for(lambda: cam.status == "busy")
    real = "/usr/bin/ffmpeg"
    (tmp_path / "ffmpeg").write_text(
        f"#!/bin/sh\nexec {real} -loglevel error -re -f lavfi -i testsrc=s=1280x720:r=30 -c:v mjpeg -f mjpeg -\n")
    assert wait_for(lambda: next(live) and cam.status == "ok")
    live.close()
