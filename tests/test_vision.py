import cv2
import numpy as np
import pytest

from studio import vision

W, H = 1280, 720


def noisy(img, rng, sigma=2):
    img = np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def room(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 170, np.uint8)
    for _ in range(140):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        color = tuple(int(c) for c in rng.integers(20, 240, 3))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 120)), y + int(rng.integers(20, 90))), color, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def toy(img, x, y, size=1.0):
    """A checkered (feature-rich) figure with its top-left corner at x, y."""
    out = img.copy()
    n = round(30 * size)
    for r in range(10):
        for c in range(8):
            color = (30, 30, 220) if (r + c) % 2 else (240, 240, 250)
            cv2.rectangle(out, (x + c * n, y + r * n), (x + c * n + n - 1, y + r * n + n - 1), color, -1)
    return out


def bump(img, dx, dy, deg):
    m = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REFLECT), m


def error(found, true):
    """Worst leftover movement, in pixels, over a grid of points."""
    g = np.float64([[x, y] for x in range(100, W, 200) for y in range(100, H, 150)])[None]
    return np.linalg.norm(cv2.transform(cv2.transform(g, true), found) - g, axis=2).max()


def test_bumps_cancelled_while_toy_walks():
    rng = np.random.default_rng(1)
    bg = room()
    anchor = noisy(toy(bg, 200, 250), rng)
    for i in range(1, 13):
        img, true = bump(toy(bg, 200 + 25 * i, 250), rng.uniform(-22, 22), rng.uniform(-14, 14), rng.uniform(-0.8, 0.8))
        m = vision.find_bump(anchor, noisy(img, rng))
        assert m is not None, i
        assert error(m, true) < 1.0, i


def test_still_camera_is_left_exactly_alone():
    rng = np.random.default_rng(2)
    bg = room()
    for size in (1.0, 1.8):
        m = vision.find_bump(noisy(toy(bg, 200, 100, size), rng), noisy(toy(bg, 212, 100, size), rng))
        assert np.array_equal(m, vision.IDENTITY)


@pytest.mark.parametrize("size", [1.0, 1.8])
def test_toy_on_plain_paper_is_not_mistaken_for_the_camera(size):
    rng = np.random.default_rng(3)
    paper = np.full((H, W, 3), (90, 170, 70), np.uint8)
    a = noisy(toy(paper, 200, 100, size), rng)
    b = noisy(toy(paper, 215, 100, size), rng)
    m = vision.find_bump(a, b)
    assert m is None or np.allclose(m, vision.IDENTITY)


def test_blank_and_big_moves_give_up():
    rng = np.random.default_rng(4)
    blank = np.full((H, W, 3), 128, np.uint8)
    assert vision.find_bump(noisy(blank, rng), noisy(blank, rng)) is None
    a = room()
    assert vision.find_bump(a, bump(a, 150, 40, 0)[0]) is None
    assert vision.find_bump(a, room(seed=9)) is None


def paper_stage():
    y, x = np.mgrid[0:H, 0:W]
    light = 1 - 0.25 * np.hypot((x - W / 2) / W, (y - H / 2) / H)
    return np.uint8(np.float32([80, 175, 70]) * light[..., None])


def test_cutout_ignores_shadow_and_dimming():
    rng = np.random.default_rng(5)
    stage = paper_stage()
    img = stage.astype(np.float32)
    shadow = np.zeros((H, W), np.float32)
    cv2.ellipse(shadow, (640, 540), (260, 60), 0, 0, 360, 1, -1)
    img *= 1 - 0.3 * cv2.GaussianBlur(shadow, (41, 41), 0)[..., None]
    truth = np.zeros((H, W), np.uint8)
    for center, r, color in (((520, 380), 130, (40, 40, 210)), ((740, 400), 110, (235, 235, 235)), ((640, 230), 70, (30, 30, 30))):
        cv2.circle(img, center, r, color, -1)
        cv2.circle(truth, center, r, 1, -1)
    img = noisy(np.clip(img * 0.9, 0, 255), rng, 3)
    mask = vision.figure_mask(img, noisy(stage, rng, 3)) > 0.5
    iou = (mask & (truth == 1)).sum() / (mask | (truth == 1)).sum()
    assert iou > 0.96


def test_empty_stage_has_no_figures():
    rng = np.random.default_rng(6)
    assert vision.figure_mask(noisy(paper_stage(), rng, 4), noisy(paper_stage(), rng, 4)).max() < 0.01


def test_fill_and_crop_sizes():
    assert vision.fill(np.zeros((500, 500, 3), np.uint8), (W, H)).shape == (H, W, 3)
    assert vision.crop(np.zeros((H, W, 3), np.uint8)).shape == (H, W, 3)


def test_paper_with_corner_stickers_is_steadied_and_cut_out():
    """The setup the README recommends."""
    rng = np.random.default_rng(7)
    stage = paper_stage()
    for cx, cy in ((130, 95), (W - 130, 95), (130, H - 95), (W - 130, H - 95)):
        for _ in range(14):
            x, y = cx + int(rng.integers(-45, 45)), cy + int(rng.integers(-30, 30))
            cv2.circle(stage, (x, y), int(rng.integers(5, 13)), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    empty, anchor = noisy(stage, rng), noisy(toy(stage, 400, 200), rng)
    assert np.allclose(vision.find_bump(anchor, empty), vision.IDENTITY)
    ignore = cv2.dilate((vision.figure_mask(anchor, empty) > 0.1).astype(np.uint8), np.ones((25, 25), np.uint8))
    for i in range(1, 7):
        img, true = bump(toy(stage, 400 + 30 * i, 200), rng.uniform(-20, 20), rng.uniform(-12, 12), rng.uniform(-0.6, 0.6))
        m = vision.find_bump(anchor, noisy(img, rng), ignore)
        assert m is not None and error(m, true) < 1.2, i
        mask = vision.crop(vision.figure_mask(vision.warp(noisy(img, rng), m), empty)) > 0.5
        truth = np.zeros((H, W), np.float32)
        truth[200:500, 400 + 30 * i:640 + 30 * i] = 1
        truth = vision.crop(truth) > 0.5
        assert (mask & truth).sum() / (mask | truth).sum() > 0.93, i


def test_empty_stage_corrects_the_ai():
    """A toy it overlooked comes back; furniture it picked up goes away."""
    rng = np.random.default_rng(8)
    bg = room()
    img, stage = noisy(toy(toy(bg, 200, 200), 800, 300), rng), noisy(bg, rng)
    guess = np.zeros((H, W), np.float32)
    guess[200:500, 200:440] = 1    # found the first toy, missed the second
    guess[20:160, 900:1200] = 0.9  # and thinks some of the room is a toy
    mask = vision.combine(guess, img, stage)
    assert mask[220:480, 220:420].mean() > 0.95
    assert mask[320:580, 820:1020].mean() > 0.95
    assert mask[30:150, 910:1190].mean() < 0.1


def test_a_toy_only_one_model_noticed_is_kept_whole():
    assert vision.sharpen(np.float32([0.5])) == 1
    assert vision.sharpen(np.float32([0.1])) == 0
