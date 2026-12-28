"""Made-up places and things, with a pretend Meshy that follows its documentation."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import pytest

from studio import meshy, painter, vision
from test_app import App, code


def dragon():
    img = np.zeros((400, 400, 4), np.uint8)
    cv2.rectangle(img, (100, 150), (299, 249), (0, 0, 255, 255), -1)
    cv2.rectangle(img, (100, 150), (149, 249), (255, 0, 0, 255), -1)  # its head, on the left
    return img


@pytest.fixture
def shop(monkeypatch):
    """The pretend Meshy. `shop.end` is how the next task turns out."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, status, body, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Retry-After", "0")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            shop.asked.append((self.path, self.headers["Authorization"], body))
            if shop.refuse:
                return self.reply(shop.refuse, b'{"code": "nope"}')
            self.reply(202, json.dumps({"id": "t1", "status": "PENDING", "output": None}).encode())

        def do_GET(self):
            if self.path == "/signed.png":
                shop.fetched.append(self.headers["Authorization"])
                return self.reply(200, shop.picture, "image/png")
            shop.polls += 1
            task = {"id": "t1", "status": "IN_PROGRESS", "output": None}
            if shop.polls > 2:
                task = {"id": "t1", "output": {"image_urls": [f"{shop.url}/signed.png"]}, **shop.end}
            self.reply(200, json.dumps(task).encode())

    shop = HTTPServer(("127.0.0.1", 0), Handler)
    shop.url = f"http://127.0.0.1:{shop.server_port}"
    shop.asked, shop.fetched, shop.polls, shop.refuse = [], [], 0, None
    shop.end = {"status": "SUCCEEDED"}
    shop.picture = cv2.imencode(".png", dragon())[1].tobytes()
    monkeypatch.setattr(meshy, "BASE", shop.url)
    monkeypatch.setenv("MESHY_API_KEY", "msy_secret")
    threading.Thread(target=shop.serve_forever, daemon=True).start()
    yield shop
    shop.shutdown()


@pytest.fixture
def app(tmp_path):
    app = App(tmp_path / "movies")
    yield app
    app.close()


def test_meshy_makes_a_thing(app, shop):
    tid = app.post("things/make", wish="a red dragon", maker="meshy")["made"]
    path, auth, body = shop.asked[0]
    assert (path, auth) == ("/text-to-image", "Bearer msy_secret")
    assert body["prompt"].endswith("a red dragon")
    assert (body["aspect_ratio"], body["background"]) == ("1:1", "transparent")
    assert shop.fetched == [None]  # the key is not sent along for the picture
    kept = cv2.imread(str(app.store.thing(tid)), cv2.IMREAD_UNCHANGED)
    assert kept.shape == (100, 200, 4)  # trimmed
    assert json.loads(app.get("/api/things")) == [tid]


def test_meshy_makes_a_place(app, shop):
    shop.picture = cv2.imencode(".png", np.full((768, 1376, 3), 90, np.uint8))[1].tobytes()
    bid = app.post("backgrounds/paint", wish="a swamp", maker="meshy")["made"]
    assert (shop.asked[0][2]["aspect_ratio"], shop.asked[0][2]["background"]) == ("16:9", "opaque")
    assert cv2.imread(str(app.store.background(bid))).shape == (720, 1280, 3)


@pytest.mark.parametrize("refuse,end,why", [
    (401, {}, "meshy-key"), (402, {}, "meshy-credits"), (500, {}, "paint"),
    (None, {"status": "FAILED", "task_error": {"code": "provider_content_refused"}}, "refused"),
    (None, {"status": "FAILED", "task_error": {"code": "timeout"}}, "paint")])
def test_meshy_troubles_are_explained(shop, refuse, end, why):
    shop.refuse, shop.end = refuse, end
    with pytest.raises(painter.CannotPaint) as e:
        meshy.thing("a hat")
    assert e.value.why == why and "msy_secret" not in str(e.value)


def test_without_a_key_nothing_is_sent(shop, monkeypatch, tmp_path):
    monkeypatch.delenv("MESHY_API_KEY")
    monkeypatch.setattr(meshy, "KEY_FILE", tmp_path / "none")
    with pytest.raises(painter.CannotPaint) as e:
        meshy.thing("a hat")
    assert e.value.why == "meshy-key" and not shop.asked


def test_things_stay_put_and_can_move_between_pictures(app):
    tid = app.store.add_thing(dragon())
    m = app.post("movies")
    path, sid = f"movies/{m['id']}/", m["scenes"][0]["id"]
    at = lambda x, **more: [{"thing": tid, "x": x, "y": 0.3, "size": 0.2, "flip": False, **more}]
    app.post(path + "snap", scene=sid, things=[])
    app.post(path + "snap", scene=sid, things=at(0.7))
    app.post(path + "snap", scene=sid)                      # left where it was
    app.post(path + "things", scene=sid, things=at(0.9))
    m = app.post(path + "snap", scene=sid)
    m = app.post(path + "snap", scene=sid, things=at(0.9, flip=True))
    assert m["scenes"][0]["things"][0]["flip"]
    frames = m["scenes"][0]["frames"]

    def centre(url):
        pic = app.picture(url).astype(int)
        red = (pic[:330, 500:, 2] > 230) & (pic[:330, 500:, 1] < 25) & (pic[:330, 500:, 0] < 25)
        return (np.where(red)[1].mean() + 500) / 1280 if red.sum() > 5000 else None

    # The red body is centred a little right of the middle, until it is flipped.
    found = [centre(f["url"]) for f in frames]
    assert found[0] is None
    assert found[1:] == pytest.approx([0.725, 0.725, 0.925, 0.875], abs=0.006)

    # Throwing a picture away takes its things along; a new scene starts empty.
    m = app.post(path + "remove", scene=sid, frame=frames[1]["id"])
    assert frames[1]["id"] not in app.store.movie(m["id"])["scenes"][0]["things"]
    assert app.post(path + "scene")["scenes"][1]["things"] == []
    assert code(app.post, path + "things", scene=sid, things=[{**at(0.1)[0], "thing": "nope"}]) == 404


def test_things_can_hang_over_the_edge_without_a_dark_rim():
    white = np.full((720, 1280, 3), 255, np.uint8)
    ball = np.zeros((300, 300, 4), np.uint8)
    cv2.circle(ball, (150, 150), 140, (255, 255, 255, 255), -1, cv2.LINE_AA)
    ball[ball[..., 3] > 0, :3] = 255  # white right up to its soft edge, black beyond
    for x, y in ((0.5, 0.5), (0, 0), (1, 1)):
        assert vision.stick(white, ball, x, y, 0.13).min() >= 253
    assert np.array_equal(vision.stick(white, dragon(), 3, 3, 0.1), white)


def test_clear_drawings_keep_their_see_through_parts():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 800"><circle cx="400" cy="400" r="200" fill="#0000ff"/></svg>'
    img = painter.rasterize(svg, (800, 800), clear=True)
    assert img.shape == (800, 800, 4) and img[5, 5, 3] == 0 and tuple(img[400, 400]) == (255, 0, 0, 255)
