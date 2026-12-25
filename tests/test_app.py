"""The whole app through its web interface, with the pretend camera."""
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from studio import cutout, painter
from studio.camera import FakeCamera, complete_jpeg
from studio.server import Handler, Studio
from studio.store import Store, load


class App:
    def __init__(self, root):
        self.store = Store(root)
        handler = type("H", (Handler,), {"studio": Studio(self.store, FakeCamera())})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.url = f"http://localhost:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.store.close()
        # Python must not exit while the pretend camera is still drawing.
        camera = self.server.RequestHandlerClass.studio.camera
        for _ in range(100):
            if camera.status == "off":
                break
            time.sleep(0.1)

    def get(self, path, headers={}):
        with urllib.request.urlopen(urllib.request.Request(self.url + path, headers=headers)) as r:
            return r.read()

    def post(self, path, headers={"X-Studio": "1"}, **body):
        req = urllib.request.Request(self.url + "/api/" + path, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req) as r:
            return json.load(r)

    def picture(self, url):
        return cv2.imdecode(np.frombuffer(self.get(url), np.uint8), cv2.IMREAD_COLOR)


@pytest.fixture
def app(tmp_path):
    app = App(tmp_path / "movies")
    yield app
    app.close()


def code(call, *args, **kw):
    with pytest.raises(urllib.error.HTTPError) as e:
        call(*args, **kw)
    return e.value.code


def test_a_movie_from_start_to_finish(app, tmp_path):
    m = app.post("movies")
    path, first = f"movies/{m['id']}/", m["scenes"][0]["id"]
    for _ in range(4):
        m = app.post(path + "snap", scene=first)
    raw = {f["id"]: app.store.raw(m["id"], f["id"]).read_bytes() for f in m["scenes"][0]["frames"]}
    urls = [f["url"] for f in m["scenes"][0]["frames"]]

    # Oops: the picture goes to the trash and the others keep their address.
    last = m["scenes"][0]["frames"][-1]["id"]
    m = app.post(path + "remove", scene=first, frame=last)
    assert [f["url"] for f in m["scenes"][0]["frames"]] == urls[:3]
    assert (app.store.root / m["id"] / "trash" / f"{last}.jpg").read_bytes() == raw[last]

    # A bumped camera still gives a still background: compare the bookshelf.
    a, b = (app.picture(u)[:55].astype(int) for u in urls[:2])
    before = [load(app.store.raw(m["id"], f["id"]))[36:88].astype(int) for f in m["scenes"][0]["frames"][:2]]
    assert abs(a - b).mean() < 0.35 * abs(before[0] - before[1]).mean()

    # A new scene, somewhere else.
    m = app.post(path + "scene")
    assert len(app.post(path + "scene")["scenes"]) == 2  # no second blank one
    second = m["scenes"][1]["id"]
    app.post(path + "stage", scene=second)
    app.post(path + "background", scene=second, background="space")
    m = app.post(path + "snap", scene=second)
    pic = app.picture(m["scenes"][1]["frames"][0]["url"])
    space = cv2.imread("studio/backgrounds/space.jpg")
    assert abs(pic[:200].astype(int) - space[:200]).mean() < 4   # sky all replaced
    assert ((pic[..., 2] > 180) & (pic[..., 0] < 80)).sum() > 8000  # red toy kept

    # Turn it off and on again, carry on, then save.
    again = App(app.store.root)
    assert json.loads(again.get("/api/movies"))[0]["id"] == m["id"]
    m = again.post(path + "snap", scene=first)
    assert [len(s["frames"]) for s in m["scenes"]] == [4, 1]
    for f in m["scenes"][0]["frames"][:3]:
        assert again.store.raw(m["id"], f["id"]).read_bytes() == raw[f["id"]]
    again.post(path + "name", name="My: Film/1")
    out = again.post(path + "save")["file"]
    assert out == again.post(path + "save")["file"]  # saving twice replaces it
    info = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", out]))["streams"][0]
    assert (info["codec_name"], info["pix_fmt"], info["width"]) == ("h264", "yuv420p", 1280)
    assert float(info["duration"]) == pytest.approx(5 / 8, abs=0.09)
    again.close()


def test_a_place_needs_no_empty_stage_picture(app):
    if not (cutout.ready() and cutout.ready(careful=False)):
        pytest.skip("AI models not downloaded")
    m = app.post("movies")
    path, sid = f"movies/{m['id']}/", m["scenes"][0]["id"]
    app.post(path + "snap", scene=sid)
    m = app.post(path + "background", scene=sid, background="space")
    assert m["scenes"][0]["placed"]
    space = cv2.imread("studio/backgrounds/space.jpg")

    def check(pic, limit):
        assert abs(pic[:200].astype(int) - space[:200]).mean() < limit
        assert ((pic[..., 2] > 180) & (pic[..., 0] < 80)).sum() > 8000

    check(app.picture(m["scenes"][0]["frames"][0]["url"]), 4)
    with urllib.request.urlopen(app.url + "/live?place=space") as r:
        data = r.read(6_000_000)
    last = data.rindex(b"\xff\xd9")  # the first few may come before the toys are found
    check(cv2.imdecode(np.frombuffer(data[data.rindex(b"\xff\xd8", 0, last):last + 2], np.uint8), 1), 8)


def test_places_can_change_partway_through_a_scene(app):
    m = app.post("movies")
    path, sid = f"movies/{m['id']}/", m["scenes"][0]["id"]
    for _ in range(5):
        m = app.post(path + "snap", scene=sid)
    ids = [f["id"] for f in m["scenes"][0]["frames"]]
    urls = lambda m: [f["url"] for f in m["scenes"][0]["frames"]]
    places = lambda m: [f["background"] for f in m["scenes"][0]["frames"]]
    put = lambda bid, start=None: app.post(path + "background", scene=sid, background=bid, **{"from": start})

    m = put("sea")
    assert places(m) == ["sea"] * 5
    before, m = urls(m), put("space", ids[2])
    assert places(m) == ["sea", "sea", "space", "space", "space"]
    assert urls(m)[:2] == before[:2] and not set(urls(m)[2:]) & set(before)
    assert m["scenes"][0]["background"] == "space"          # the next picture's place
    assert places(put("snow", ids[0])) == ["snow", "snow", "space", "space", "space"]
    assert places(put("castle")) == ["snow", "snow", "castle", "castle", "castle"]
    assert places(put(None, ids[4])) == ["snow", "snow", "castle", "castle", None]
    # Throwing away the picture where it changed keeps the change.
    m = app.post(path + "remove", scene=sid, frame=ids[2])
    assert places(m) == ["snow", "snow", "castle", None]
    assert places(put("snow", ids[3])) == ["snow", "snow", "snow", None]
    assert app.post(path + "scene")["scenes"][1]["background"] is None
    assert code(app.post, path + "background", scene=sid, background="sea", **{"from": "nope"}) == 404


def test_two_movies_with_one_name_do_not_overwrite(app):
    files = set()
    for _ in range(2):
        m = app.post("movies")
        app.post(f"movies/{m['id']}/snap", scene=m["scenes"][0]["id"])
        app.post(f"movies/{m['id']}/name", name="Robot")
        files.add(app.post(f"movies/{m['id']}/save")["file"])
    assert len(files) == 2


def test_a_deleted_movie_can_be_rescued(app):
    keep, gone = app.post("movies"), app.post("movies")
    m = app.post(f"movies/{gone['id']}/snap", scene=gone["scenes"][0]["id"])
    pic = f"raw/{m['scenes'][0]['frames'][0]['id']}.jpg"
    saved = app.post(f"movies/{gone['id']}/save")["file"]
    app.post(f"movies/{gone['id']}/delete")
    assert [x["id"] for x in json.loads(app.get("/api/movies"))] == [keep["id"]]
    assert code(app.post, f"movies/{gone['id']}/delete") == 404
    assert code(app.post, "movies/trash/delete") == 404
    assert (app.store.root / "trash" / gone["id"] / pic).exists() and os.path.exists(saved)


def test_other_sites_and_bad_addresses_are_refused(app):
    assert code(app.post, "movies", headers={}) == 403
    assert code(app.get, "/api/movies", headers={"Host": "evil.example"}) == 403
    assert code(app.get, "/api/movies/..%2f..") == 404
    assert code(app.get, "/static/..%2fserver.py") == 404
    assert code(app.get, "/background/nope") == 404


def test_live_view_streams_pictures(app):
    with urllib.request.urlopen(app.url + "/live") as r:
        assert r.read(200_000).count(b"--pic") >= 1


def test_webcam_jpegs_without_tables_are_completed():
    data = cv2.imencode(".jpg", np.full((48, 48, 3), 99, np.uint8))[1].tobytes()
    bare, i = data[:2], 2
    while data[i + 1] != 0xDA:
        n = 2 + int.from_bytes(data[i + 2:i + 4], "big")
        bare += b"" if data[i + 1] == 0xC4 else data[i:i + n]
        i += n
    fixed = complete_jpeg(bare + data[i:])
    assert b"\xff\xc4" in fixed
    assert abs(int(cv2.imdecode(np.frombuffer(fixed, np.uint8), 1).mean()) - 99) <= 2
    assert complete_jpeg(data) == data


SVG = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1280 720">%s</svg>'


def test_drawings_are_drawn_and_nasty_ones_refused():
    img = painter.rasterize(SVG % '<rect width="1280" height="720" fill="#ff0000"/>')
    assert img.shape == (720, 1280, 3) and tuple(img[300, 600]) == (0, 0, 255)
    for bad in ('<image href="file:///etc/passwd"/>', "<script>1</script>",
                '<use xlink:href="http://x/y.svg#a"/>', "<rect"):
        with pytest.raises(painter.CannotPaint):
            painter.rasterize(SVG % bad)
    with pytest.raises(painter.CannotPaint):
        painter.rasterize('<!DOCTYPE svg [<!ENTITY a "b">]>' + SVG % "")
