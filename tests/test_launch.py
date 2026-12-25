"""Opening the app twice uses one server; a stand-in browser keeps it quiet."""
import os
import socket
import subprocess
import time


def test_second_launch_reuses_the_first(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    (tmp_path / "chromium").write_text(f'#!/bin/sh\necho "$1" >> {tmp_path}/opened\n')
    (tmp_path / "chromium").chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    cmd = ["./stop-motion-studio", "--fake-camera", "--port", port, "--movies", str(tmp_path / "m")]
    opened = tmp_path / "opened"
    first = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if opened.exists():
                break
            time.sleep(0.1)
        assert subprocess.run(cmd, env=env, timeout=15).returncode == 0
        assert first.poll() is None
        time.sleep(0.3)
        assert opened.read_text().split() == [f"--app=http://localhost:{port}"] * 2
    finally:
        first.terminate()
        first.wait()
