"""Picture maths: cancel camera bumps, and cut figures out of an empty stage.

Nothing here touches the disk. Images are BGR uint8 arrays, transforms are 2x3
float arrays that map a picture onto its anchor picture.
"""
import cv2
import numpy as np

IDENTITY = np.float64([[1, 0, 0], [0, 1, 0]])

# Every finished picture loses this much on each side. It hides the edges that
# stabilizing exposes, and it is constant so the movie never "breathes".
CROP = 0.05


# ---------------------------------------------------------------- stabilizing

def _gray(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (3, 3), 0)


def _features(gray, ignore=None):
    """Corners spread evenly over the picture, so one busy toy can't dominate."""
    h, w = gray.shape
    rows, cols = 6, 8
    points = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = h * r // rows, h * (r + 1) // rows
            x0, x1 = w * c // cols, w * (c + 1) // cols
            mask = None
            if ignore is not None:
                mask = np.where(ignore[y0:y1, x0:x1] > 0, 0, 255).astype(np.uint8)
            cell = gray[y0:y1, x0:x1]
            if cell.std() < 2.5:  # plain paper: only sensor noise here
                continue
            found = cv2.goodFeaturesToTrack(cell, 12, 0.05, 8, mask=mask)
            if found is not None:
                points.append(found.reshape(-1, 2) + (x0, y0))
    if not points:
        return np.empty((0, 2), np.float32)
    return np.concatenate(points).astype(np.float32)


def _rigid(src, dst):
    """Best shift + rotation (no zoom) taking src points onto dst points."""
    cs, cd = src.mean(0), dst.mean(0)
    a, b = src - cs, dst - cd
    angle = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    return np.hstack([rot, (cd - rot @ cs)[:, None]])


def _covers(points, shape):
    """True if the points span enough of the picture to be the room, not a toy."""
    if len(points) < 12:
        return False
    hull = cv2.contourArea(cv2.convexHull(points.astype(np.float32)))
    return hull >= 0.45 * shape[0] * shape[1]


def _fits_in_crop(m, shape):
    """True if the crop hides every edge this transform would expose."""
    h, w = shape
    mx, my = w * CROP, h * CROP
    corners = np.float64([[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]])
    back = cv2.transform(corners[None], cv2.invertAffineTransform(m))[0]
    return (back.min() >= -0.5 and back[:, 0].max() <= w + 0.5
            and back[:, 1].max() <= h + 0.5)


def find_bump(anchor, img, ignore=None):
    """Transform that lines `img` up with `anchor`, or None if we can't tell.

    None means "leave the picture alone": too little background to go on, or
    the camera was really moved rather than nudged. `ignore` is an optional
    mask of the figures in `anchor`.
    """
    ga, gi = _gray(anchor), _gray(img)
    pts = _features(ga, ignore)
    if len(pts) < 12:
        return None
    lk = dict(winSize=(31, 31), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    there, ok1, _ = cv2.calcOpticalFlowPyrLK(ga, gi, pts, None, **lk)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(gi, ga, there, None, **lk)
    good = ((ok1.ravel() == 1) & (ok2.ravel() == 1)
            & (np.linalg.norm(pts - back, axis=1) < 0.7))
    a, b = pts[good].astype(np.float64), there[good].astype(np.float64)
    if len(a) < 12:
        return None

    # If plenty of the picture didn't move at all, the camera didn't move, no
    # matter how many corners the figures have.
    still = np.linalg.norm(a - b, axis=1) < 0.4
    if still.mean() > 0.35 and _covers(a[still], ga.shape):
        return IDENTITY.copy()

    cv2.setRNGSeed(1)
    m, inliers = cv2.estimateAffinePartial2D(b, a, method=cv2.RANSAC,
                                             ransacReprojThreshold=1.5, maxIters=4000)
    if m is None:
        return None
    keep = inliers.ravel() == 1
    if abs(np.hypot(m[0, 0], m[1, 0]) - 1) > 0.02:
        return None
    if keep.mean() < 0.3 or not _covers(a[keep], ga.shape):
        return None
    m = _rigid(b[keep], a[keep])
    return m if _fits_in_crop(m, ga.shape) else None


def warp(img, m):
    if np.allclose(m, IDENTITY):
        return img
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def crop(img):
    h, w = img.shape[:2]
    dx, dy = round(w * CROP), round(h * CROP)
    return cv2.resize(img[dy:h - dy, dx:w - dx], (w, h), interpolation=cv2.INTER_CUBIC)


# ---------------------------------------------------------- cutting figures out

KEY_LOW, KEY_HIGH = 20.0, 42.0  # colour distance: surely stage .. surely figure


def _stage_distance(img, stage):
    """How unlike the empty stage each pixel is, forgiving shadows and dimming."""
    k = (img * stage).sum(2) / np.maximum((stage * stage).sum(2), 1)
    k = np.clip(k, 0.6, 1.15)
    return np.linalg.norm(img - stage * k[..., None], axis=2)


def figure_mask(img, stage):
    """0..1 mask of whatever is in `img` but not in the empty `stage` picture."""
    a = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)
    b = cv2.GaussianBlur(stage, (5, 5), 0).astype(np.float32)
    dist = _stage_distance(a, b)
    # Webcams shift their colours when a bright toy appears; undo that using
    # the parts that still look like the stage.
    calm = dist < KEY_HIGH
    if calm.mean() > 0.15:
        some = calm[::4, ::4]
        gain = np.median(a[::4, ::4][some] / np.maximum(b[::4, ::4][some], 1), axis=0)
        dist = _stage_distance(a, b * np.clip(gain, 0.7, 1.4))

    solid = (dist > (KEY_LOW + KEY_HIGH) / 2).astype(np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    area = solid.size
    # Drop specks, then fill pinholes (but not the gap under an arm).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < area * 0.0004
    small[0] = False
    solid[small[labels]] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - solid, connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < area * 0.0006
    small[0] = False
    solid[small[labels]] = 1

    solid = cv2.erode(solid, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(solid.astype(np.float32), (5, 5), 0)


def composite(img, mask, background):
    m = mask[..., None]
    return np.clip(img * m + background * (1 - m) + 0.5, 0, 255).astype(np.uint8)


def fill(img, size):
    """Scale and centre-crop a background so it fills (width, height)."""
    w, h = size
    s = max(w / img.shape[1], h / img.shape[0])
    nw, nh = max(w, round(img.shape[1] * s)), max(h, round(img.shape[0] * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x, y = (nw - w) // 2, (nh - h) // 2
    return img[y:y + h, x:x + w]


# --------------------------------------------- combining with the AI's opinion

def sharpen(guess):
    """Turn a hesitant 0..1 guess into a firm mask with soft edges.

    Generous on purpose: something only one of two models noticed (a guess of
    0.5) is kept whole. A bit of clutter is better than half a monster.
    """
    x = np.clip((guess - 0.15) / 0.25, 0, 1)
    return x * x * (3 - 2 * x)


def combine(guess, img, stage):
    """The AI's guess, corrected by a picture of the empty stage.

    The AI knows what toys look like but can overlook one, or pick up part of
    the room. The empty stage knows exactly what was added.
    """
    added = figure_mask(img, stage)
    a = cv2.GaussianBlur(img, (9, 9), 0).astype(np.float32)
    b = cv2.GaussianBlur(stage, (9, 9), 0).astype(np.float32)
    calm = (added < 0.05) & (guess < 0.15)
    if calm.mean() > 0.1:
        some = calm[::4, ::4]
        b *= np.clip(np.median(a[::4, ::4][some] / np.maximum(b[::4, ::4][some], 1), axis=0), 0.7, 1.4)
    same = (np.linalg.norm(a - b, axis=2) < 12).astype(np.uint8)
    # Only believe "nothing changed here" over a good-sized patch.
    same = cv2.morphologyEx(same, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    same = cv2.GaussianBlur(same.astype(np.float32), (5, 5), 0)
    # Something was added that the AI overlooked: a solid lump, not a thin edge.
    lump = cv2.morphologyEx(added, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    return np.maximum(sharpen(guess), lump) * (1 - same)


# ------------------------------------------------------------ see-through things

def resize_clear(img, scale):
    """Resize a BGRA picture without a dark or bright rim appearing around it."""
    size = max(1, round(img.shape[1] * scale)), max(1, round(img.shape[0] * scale))
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    alpha = img[..., 3:].astype(np.float32) / 255
    solid = cv2.resize(np.dstack([img[..., :3] * alpha, alpha]).astype(np.float32), size, interpolation=how)
    colour = solid[..., :3] / np.maximum(solid[..., 3:], 1e-4)
    return np.uint8(np.clip(np.dstack([colour, solid[..., 3] * 255]) + 0.5, 0, 255))


def stick(picture, thing, x, y, size, flip=False):
    """Put a BGRA thing on a picture: centre at x, y and `size` wide, as shares of it."""
    h, w = picture.shape[:2]
    thing = resize_clear(thing[:, ::-1] if flip else thing, size * w / thing.shape[1])
    th, tw = thing.shape[:2]
    left, top = round(x * w - tw / 2), round(y * h - th / 2)
    x0, y0, x1, y1 = max(left, 0), max(top, 0), min(left + tw, w), min(top + th, h)
    if x0 >= x1 or y0 >= y1:
        return picture
    part = thing[y0 - top:y1 - top, x0 - left:x1 - left].astype(np.float32)
    out = picture.copy()
    out[y0:y1, x0:x1] = composite(part[..., :3], part[..., 3] / 255, picture[y0:y1, x0:x1])
    return out
