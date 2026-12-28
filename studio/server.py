"""Stop Motion Studio: a small web server for this computer only."""
import argparse
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from . import cutout, live, meshy, painter, vision, voice
from .camera import Camera, FakeCamera
from .store import FPS, Missing, Store, jpeg, load

STATIC = Path(__file__).parent / "static"
IDLE = 180  # quit this many seconds after the last window closes


class NoCamera(Exception):
    pass


class Studio:
    def __init__(self, store, camera, listener=None):
        self.store, self.camera = store, camera
        self.listener = listener or voice.Listener()
        self.busy, self.last = 0, time.monotonic()
        self.count = threading.Lock()

    def view(self, movie):
        scenes = []
        for s in movie["scenes"]:
            places = self.store.places(s)
            pics = [{"id": f, "url": f"/pic/{movie['id']}/{s['id']}/{f}?v={v}", "background": b}
                    for f, v, b in zip(s["frames"], self.store.versions(s), places)]
            now = places[-1] if places else s["background"]  # for the next picture
            scenes.append({"id": s["id"], "frames": pics, "stage": bool(s["stage"]),
                           "background": now, "placed": self.store.placed(s, now),
                           "things": s.get("now", [])})
        return {"id": movie["id"], "name": movie["name"], "scenes": scenes, "fps": FPS,
                "clever": cutout.ready(), "voice": voice.ready(), "meshy": bool(meshy.key()),
                "livePlaces": cutout.ready(careful=False)}

    def shoot(self, empty=False):
        data = self.camera.snap(empty)
        if data is None:
            raise NoCamera()
        return data

    def make(self, kind, body):
        """Have Claude or Meshy make a place or a thing. Returns its id."""
        wish = painter.tidy(body.get("wish", ""))
        if body.get("maker") == "meshy":
            data = np.frombuffer(getattr(meshy, kind)(wish), np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED if kind == "thing" else cv2.IMREAD_COLOR)
            if img is None:
                raise painter.CannotPaint("Meshy's picture cannot be read")
        else:
            img = getattr(painter, kind)(wish)
        if kind == "place":
            return self.store.add_background(jpeg(vision.fill(img, (1280, 720))))
        try:
            return self.store.add_thing(img)
        except ValueError as e:
            raise painter.CannotPaint(f"cannot use this thing: {e}")

    def get(self, parts):
        match parts:
            case ["movies"]:
                return [self.view(m) for m in self.store.movies()]
            case ["movies", mid]:
                return self.view(self.store.movie(mid))
            case ["backgrounds"]:
                return self.store.backgrounds()
            case ["things"]:
                return self.store.things()
            case ["camera"]:
                return {"status": self.camera.status}
            case ["listen"]:
                return {"state": self.listener.state}
        raise Missing()

    def post(self, parts, body):
        store = self.store
        match parts:
            case ["movies"]:
                return self.view(store.create())
            case ["movies", mid, "delete"]:
                store.remove(mid)
                return {}
            case ["movies", mid, "name"]:
                return self.view(store.rename(mid, body.get("name", "")))
            case ["movies", mid, "scene"]:
                return self.view(store.add_scene(mid))
            case ["movies", mid, "snap"]:
                store.scene(store.movie(mid), body.get("scene"))
                return self.view(store.add_frame(mid, body["scene"], self.shoot(), body.get("things")))
            case ["movies", mid, "things"]:
                return self.view(store.set_things(mid, body.get("scene"), body.get("things")))
            case ["movies", mid, "remove"]:
                return self.view(store.remove_frame(mid, body.get("scene"), body.get("frame")))
            case ["movies", mid, "stage"]:
                store.scene(store.movie(mid), body.get("scene"))
                return self.view(store.set_stage(mid, body["scene"], self.shoot(empty=True)))
            case ["movies", mid, "background"]:
                return self.view(store.set_background(mid, body.get("scene"), body.get("background"),
                                                      body.get("from")))
            case ["movies", mid, "save"]:
                return {"file": str(store.export(mid))}
            case ["listen"]:
                return {"text": self.listener.listen()}
            case ["listen", "stop"]:
                self.listener.stop(cancel=bool(body.get("cancel")))
                return {}
            case ["backgrounds", "photo"]:
                # Keep just the part that was on the screen.
                img = cv2.imdecode(np.frombuffer(self.shoot(), np.uint8), cv2.IMREAD_COLOR)
                return {"background": store.add_background(jpeg(vision.crop(img)))}
            case ["backgrounds", "paint"]:
                return {"made": self.make("place", body)}
            case ["things", "make"]:
                return {"made": self.make("thing", body)}
        raise Missing()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    studio = None

    def log_message(self, *args):
        pass

    def _send(self, data, kind, status=200, cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def _json(self, value, status=200):
        try:
            self._send(json.dumps(value).encode(), "application/json", status)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the page stopped waiting for this

    def _handle(self, work):
        studio = self.studio
        with studio.count:
            studio.busy += 1
        try:
            # Other web sites must not be able to reach in through the browser.
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in ("localhost", "127.0.0.1"):
                return self._json({"error": "forbidden"}, 403)
            work()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except (Missing, FileNotFoundError):
            self._json({"error": "missing"}, 404)
        except NoCamera:
            self._json({"error": "camera"}, 503)
        except voice.NoMicrophone:
            self._json({"error": "mic"}, 503)
        except painter.CannotPaint as e:
            print("painting failed:", e, file=sys.stderr)
            self._json({"error": e.why}, 502)
        except Exception:
            traceback.print_exc()
            self._json({"error": "oops"}, 500)
        finally:
            with studio.count:
                studio.busy -= 1
                studio.last = time.monotonic()

    def do_GET(self):
        self._handle(self._get)

    def do_POST(self):
        self._handle(self._post)

    def _post(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(min(length, 100_000))
        if self.headers.get("X-Studio") != "1":
            return self._json({"error": "forbidden"}, 403)
        body = json.loads(raw or b"{}")
        self._json(self.studio.post(urlsplit(self.path).path.strip("/").split("/")[1:], body))

    def _get(self):
        url = urlsplit(self.path)
        parts, query = url.path.strip("/").split("/"), parse_qs(url.query)
        store = self.studio.store
        match parts:
            case ["api", *rest]:
                self._json(self.studio.get(rest))
            case ["live"]:
                place = query.get("place")
                self._live(store.background(place[0]) if place else None)
            case ["pic", mid, sid, fid]:
                self._picture(store.picture(mid, sid, fid), "small" in query)
            case ["raw", mid, fid]:
                self._picture(store.raw(mid, fid), False)
            case ["background", bid]:
                self._picture(store.background(bid), "small" in query)
            case ["thing", tid]:
                self._send(store.thing(tid).read_bytes(), "image/png", cache="private, max-age=86400")
            case [""]:
                self._static("index.html")
            case ["static", name]:
                self._static(name)
            case _:
                raise Missing()

    def _picture(self, path, small):
        data = jpeg(cv2.resize(load(path), (240, 135), interpolation=cv2.INTER_AREA), 85) \
            if small else path.read_bytes()
        self._send(data, "image/jpeg", cache="private, max-age=86400")

    def _static(self, name):
        path = STATIC / Path(name).name
        self._send(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "text/plain")

    def _live(self, place=None):
        self.close_connection = True
        self.connection.settimeout(10)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=pic")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        frames = self.studio.camera.frames()
        placed = place and cutout.ready(careful=False)
        shown = live.in_place(frames, load(place)) if placed else frames
        try:
            last = None
            for frame in shown:
                # Re-send the last picture when nothing is new: it is harmless,
                # and it is how we notice that the window was closed.
                last = frame or last
                if last:
                    self.wfile.write(b"--pic\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(last)).encode() + b"\r\n\r\n" + last + b"\r\n")
        except (TimeoutError, OSError):
            pass
        finally:
            shown.close()
            frames.close()


def open_window(url):
    for browser in ("chromium", "google-chrome", "chromium-browser"):
        if shutil.which(browser):
            cmd = [browser, f"--app={url}", "--start-maximized"]
            break
    else:
        cmd = ["xdg-open", url]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


def running(url):
    try:
        with urllib.request.urlopen(url + "/api/camera", timeout=2) as r:
            return "status" in json.load(r)
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--movies", type=Path, default=Path.home() / "Videos" / "StopMotion",
                    help="where movies are kept (default: %(default)s)")
    ap.add_argument("--device", help="camera to use instead of looking for the HUE")
    ap.add_argument("--microphone", default="default",
                    help="PulseAudio source to listen to (default: the one chosen in Settings)")
    ap.add_argument("--fake-camera", action="store_true", help="pretend stage, for testing")
    ap.add_argument("--no-window", action="store_true", help="only run the server")
    args = ap.parse_args()

    cv2.setNumThreads(4)  # as quick as using every core here, and much cooler
    url = f"http://localhost:{args.port}"
    if not args.no_window and running(url):
        return open_window(url)
    Handler.studio = studio = Studio(
        Store(args.movies), FakeCamera() if args.fake_camera else Camera(args.device),
        voice.Listener(args.microphone))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True

    def idle():
        while args.no_window or studio.busy or time.monotonic() - studio.last < IDLE:
            time.sleep(5)
        os._exit(0)
    threading.Thread(target=idle, daemon=True).start()
    threading.Thread(target=cutout.warm_up, daemon=True).start()
    if not args.no_window:
        open_window(url)
    print(f"Stop Motion Studio is at {url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        os._exit(0)  # every file is written in one go, so stopping is always safe


if __name__ == "__main__":
    main()
