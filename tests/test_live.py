"""The live view stays quick and keeps up, even when the model is slow."""
import time

import cv2
import numpy as np

from studio import live, vision

W, H = 1280, 720


def scene(x):
    rng = np.random.default_rng(0)
    img = np.full((H, W, 3), 120, np.uint8)
    img = cv2.resize(rng.integers(90, 150, (45, 80, 3), np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    toy = cv2.resize(rng.integers(0, 255, (8, 6, 3), np.uint8), (240, 320), interpolation=cv2.INTER_NEAREST)
    toy[..., 2] = 255
    img[200:520, x:x + 240] = toy
    return img


def slow_model(img):
    time.sleep(0.25)
    return cv2.GaussianBlur((img[..., 2] > 200).astype(np.float32), (3, 3), 0)


def test_outline_follows_a_moving_toy_between_answers(monkeypatch):
    monkeypatch.setattr(live.Finder.__init__, "__defaults__", (slow_model,))
    back = np.zeros((H, W, 3), np.uint8)
    back[:] = (200, 0, 0)

    def camera():
        jpeg = cv2.imencode(".jpg", scene(300))[1].tobytes()
        for _ in range(30):  # stand still until the first answer
            yield jpeg
            time.sleep(0.033)
        for x in range(300, 460, 8):
            truth.append(vision.crop(scene(x)))
            yield cv2.imencode(".jpg", scene(x))[1].tobytes()
            time.sleep(0.033)

    truth, scores, spent = [], [], []
    view = live.in_place(camera(), back)
    while True:
        start = time.perf_counter()
        out = next(view, None)
        if out is None:
            break
        spent.append(time.perf_counter() - start - 0.033)
        if truth:
            shown = cv2.imdecode(np.frombuffer(out, np.uint8), 1)
            want = cv2.medianBlur((truth[-1][..., 2] > 200).astype(np.uint8), 9) == 1
            got = ~((shown[..., 0] > 160) & (shown[..., 2] < 60))
            scores.append((want & got).sum() / (want | got).sum())
    assert min(scores) > 0.8 and np.median(scores) > 0.9
    assert np.median(spent) < 0.08  # nowhere near the model's 0.25 s
