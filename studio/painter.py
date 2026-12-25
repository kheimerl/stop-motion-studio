"""Backgrounds painted by Claude, as SVG drawings.

Only the words the child typed or said are sent, as text. No photos leave this computer.
"""
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import cv2
import gi
import numpy as np

gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg  # noqa: E402

SIZE = (1280, 720)
ASK = """You paint backdrops for stop-motion films. Reply with one SVG drawing \
and nothing else.

- viewBox="0 0 1280 720", filling the whole picture with no blank edges.
- Figures will stand in front of it, so put the ground in the lowest quarter \
and keep the lower middle fairly calm.
- Paint everything that is asked for. Monsters, creatures, robots, people and \
battles belong in the picture when they are mentioned: make them large, \
detailed and as fierce as described, to the sides or behind the lower middle. \
If none are mentioned, leave the set empty.
- Follow the style and mood that are asked for. If none is given, make it \
cinematic and naturalistic, like a matte painting: believable proportions and \
colours, one clear light source, atmospheric depth, texture and irregular \
natural shapes. Avoid a cartoon or clip-art look: no outlines, no candy \
colours, no simple rounded shapes.
- No writing or letters.
- Plain SVG shapes, paths, gradients and filters (blur, turbulence, lighting) \
only: no <image>, <script>, <style>, <foreignObject>, animation or outside \
links. Stay under 250 lines."""


class CannotPaint(Exception):
    pass


def rasterize(svg):
    """Draw an untrusted SVG string as a BGR picture."""
    if re.search(r"<!\s*(DOCTYPE|ENTITY)", svg, re.I) or len(svg) > 400_000:
        raise CannotPaint("unexpected drawing")
    try:
        tree = ET.fromstring(svg)
    except ET.ParseError as e:
        raise CannotPaint(f"broken drawing: {e}")
    for node in tree.iter():
        tag = str(node.tag).rsplit("}", 1)[-1].lower()
        if tag in ("image", "script", "foreignobject", "style"):
            raise CannotPaint(f"unexpected <{tag}>")
        for key, value in node.attrib.items():
            if key.rsplit("}", 1)[-1] == "href" and not value.startswith("#"):
                raise CannotPaint("outside link")
    w, h = SIZE
    tree.set("width", str(w))
    tree.set("height", str(h))
    try:
        handle = Rsvg.Handle.new_from_data(ET.tostring(tree))
        pix = handle.get_pixbuf()
        data, stride, deep = pix.get_pixels(), pix.get_rowstride(), pix.get_n_channels()
        rows = [np.frombuffer(data, np.uint8, pix.get_width() * deep, y * stride)
                for y in range(pix.get_height())]
    except Exception as e:
        raise CannotPaint(f"could not draw it: {e}")
    img = np.stack(rows).reshape(len(rows), -1, deep).astype(np.float32)
    if deep == 4:  # put anything see-through on white
        alpha = img[..., 3:] / 255
        img = img[..., :3] * alpha + 255 * (1 - alpha)
    img = img[..., 2::-1].round().astype(np.uint8)
    return img if img.shape[:2] == (h, w) else cv2.resize(img, (w, h))


def paint(wish, timeout=180, model="sonnet", effort="low"):
    wish = " ".join(str(wish).split())[:300]
    if not wish:
        raise CannotPaint("nothing asked for")
    with tempfile.TemporaryDirectory() as empty:
        try:
            done = subprocess.run(
                ["claude", "-p", "--safe-mode", "--tools", "", "--no-session-persistence",
                 "--model", model, "--effort", effort, "--system-prompt", ASK],
                input=f"The backdrop: {wish}", text=True, capture_output=True,
                timeout=timeout, cwd=empty)
        except FileNotFoundError:
            raise CannotPaint("Claude is not installed")
        except subprocess.TimeoutExpired:
            raise CannotPaint("Claude took too long")
    found = re.search(r"<svg\b.*</svg>", done.stdout, re.S)
    if done.returncode or not found:
        raise CannotPaint((done.stderr or done.stdout).strip()[:300] or "no drawing")
    return rasterize(found.group())
