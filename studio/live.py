"""The live view with the toys already standing in their new place.

Finding the toys takes much longer than one camera frame. So every frame is
shown at once, using the latest known outline, moved along with whatever has
moved since; the model catches up on its own thread.
"""
import threading
import time

import cv2
import numpy as np

from . import cutout, vision

SMALL = (320, 180)  # outlines are kept at this size
FIRM = np.uint8(np.round(vision.sharpen(np.arange(256, dtype=np.float32) / 255) * 255))
_GRID = np.dstack(np.meshgrid(np.arange(SMALL[0]), np.arange(SMALL[1]))).astype(np.float32)


def _follow(flow, mask, then, now):
    """Move an outline found in picture `then` to where things are `now`."""
    return cv2.remap(mask, _GRID + flow.calc(now, then, None), None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _flow():
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)


class Finder:
    """Keeps finding the toys in the newest picture it was shown."""

    def __init__(self, find=cutout.quick):
        self._find = find
        self._cond = threading.Condition()
        self._next, self._open = None, True
        self.found = None  # (outline, the small grey picture it belongs to)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def show(self, img, grey):
        with self._cond:
            self._next = img, grey
            self._cond.notify()

    def close(self):
        with self._cond:
            self._open = False
            self._cond.notify()
        self._thread.join()

    def _run(self):
        flow = _flow()
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._next or not self._open)
                if not self._open:
                    return
                (img, grey), self._next = self._next, None
            start = time.monotonic()
            mask = cv2.resize(self._find(img), SMALL, interpolation=cv2.INTER_AREA)
            if self.found:  # a little of the previous answer calms flicker
                mask = 0.75 * mask + 0.25 * _follow(flow, *self.found, grey)
            self.found = mask, grey
            # Never use the whole computer: rest a quarter of the time.
            time.sleep((time.monotonic() - start) / 3)


def in_place(frames, back):
    """Turn camera JPEGs into JPEGs with `back` behind the toys."""
    finder, flow, sized = Finder(), _flow(), None
    try:
        for frame in frames:
            if frame is None:
                yield None
                continue
            img = vision.crop(cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR))
            size = img.shape[1], img.shape[0]
            small = cv2.resize(img, SMALL, interpolation=cv2.INTER_AREA)
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            finder.show(img, grey)
            if finder.found:
                if sized is None:
                    sized = vision.fill(back, size)
                mask = np.uint8(np.clip(_follow(flow, *finder.found, grey), 0, 1) * 255)
                mask = cv2.LUT(cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR), FIRM)
                mask = mask.astype(np.float32) / 255
                img = cv2.blendLinear(img, sized, mask, 1 - mask)
            yield cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    finally:
        finder.close()
