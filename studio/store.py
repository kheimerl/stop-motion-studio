"""Movies on disk.

    <root>/<movie>/project.json   name, and scenes in order
    <root>/<movie>/raw/           pictures exactly as the camera took them
    <root>/<movie>/trash/         pictures the kids threw away
    <root>/<movie>/cache/         finished pictures; safe to delete
    <root>/trash/<movie>/         whole movies that were thrown away
    <root>/backgrounds/           drawings and made-up places
    <root>/things/                made-up things to put in a scene, see-through PNGs
    <root>/<Movie name>.mp4       saved movies

A scene has frames, an optional background (which `changes` can switch at
any frame), `things` lying on each frame, and an optional picture of its
empty stage that makes cutting out the toys more exact. Raw pictures are never changed, so either can be changed later.
"""
import hashlib
import json
import os
import queue
import re
import secrets
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import cutout, vision

FPS = 8  # pictures per second in the finished movie
MOST_THINGS = 12  # in one picture
LOOK = 2  # raise this when finished pictures should be made afresh
HERE = Path(__file__).parent
ID = re.compile(r"[a-z0-9]{1,40}")


class Missing(Exception):
    pass


def new_id():
    return time.strftime("%Y%m%d%H%M%S") + secrets.token_hex(3)


def check(ident):
    if not isinstance(ident, str) or not ID.fullmatch(ident):
        raise Missing(ident)
    return ident


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise Missing(str(path))
    return img


def jpeg(img, quality=93):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()      # project.json files
        self.aligning = threading.Lock()   # align-*.json files
        self.guessing = threading.Lock()   # one picture at a time: it uses many cores
        self.ahead = queue.Queue()
        self.helper = threading.Thread(target=self._guess_ahead, daemon=True)
        self.helper.start()

    def close(self):
        """Finish looking ahead. A model must not be cut off half-way."""
        self.ahead.put(None)
        self.helper.join()

    # ------------------------------------------------------------ movies
    def _dir(self, mid):
        return self.root / check(mid)

    def movie(self, mid):
        path = self._dir(mid) / "project.json"
        if not path.exists():
            raise Missing(mid)
        return json.loads(path.read_text())

    def _save(self, movie):
        write_atomic(self._dir(movie["id"]) / "project.json",
                     json.dumps(movie, indent=1).encode())

    def movies(self):
        found = []
        for path in self.root.glob("*/project.json"):
            try:
                movie = json.loads(path.read_text())
                movie["changed"] = path.stat().st_mtime
                found.append(movie)
            except (ValueError, OSError):
                continue
        return sorted(found, key=lambda m: -m["changed"])

    def create(self):
        with self.lock:
            taken = {m["name"] for m in self.movies()}
            n = 1
            while f"Movie {n}" in taken:
                n += 1
            movie = {"id": new_id(), "name": f"Movie {n}", "scenes": [self._scene()]}
            self._save(movie)
            return movie

    @staticmethod
    def _scene(like=None):
        like = like or {}
        places = Store.places(like) if like else []
        return {"id": new_id(), "frames": [], "stage": like.get("stage"),
                "background": places[-1] if places else like.get("background")}

    @staticmethod
    def places(scene):
        """The background of each frame, in order."""
        now, found = scene["background"], []
        for fid in scene["frames"]:
            now = scene.get("changes", {}).get(fid, now)
            found.append(now)
        return found

    @staticmethod
    def _set_places(scene, places):
        """Store them as the first one plus the frames where it changes."""
        if places:
            scene["background"] = places[0]
        scene["changes"] = {f: b for f, b, before in
                            zip(scene["frames"][1:], places[1:], places) if b != before}

    def remove(self, mid):
        """Put a movie in the trash. Its saved MP4, if any, stays."""
        with self.lock:
            self.movie(mid)
            trash = self.root / "trash"
            trash.mkdir(exist_ok=True)
            os.replace(self._dir(mid), trash / mid)

    def rename(self, mid, name):
        name = " ".join(str(name).split())[:40]
        with self.lock:
            movie = self.movie(mid)
            if name:
                movie["name"] = name
                self._save(movie)
            return movie

    @staticmethod
    def scene(movie, sid):
        for scene in movie["scenes"]:
            if scene["id"] == sid:
                return scene
        raise Missing(sid)

    def add_scene(self, mid):
        """A new scene at the end, in the same place as the last one."""
        with self.lock:
            movie = self.movie(mid)
            if movie["scenes"][-1]["frames"]:
                movie["scenes"].append(self._scene(movie["scenes"][-1]))
                self._save(movie)
            return movie

    def _clean_things(self, things):
        """Check what a page sent: [{thing, x, y, size, flip}], as shares of the picture."""
        clean = []
        for t in list(things or [])[:MOST_THINGS]:
            self.thing(t["thing"])
            place = {k: min(max(float(t[k]), low), high)
                     for k, low, high in (("x", 0, 1), ("y", 0, 1), ("size", 0.03, 1.5))}
            if not all(v == v for v in place.values()):  # NaN
                raise Missing("place")
            clean.append({"thing": t["thing"], **place, "flip": bool(t.get("flip"))})
        return clean

    def set_things(self, mid, sid, things):
        """Where things are now; the next picture is taken with them."""
        with self.lock:
            movie = self.movie(mid)
            self.scene(movie, sid)["now"] = self._clean_things(things)
            self._save(movie)
            return movie

    def add_frame(self, mid, sid, data, things=None):
        with self.lock:
            movie = self.movie(mid)
            scene, fid = self.scene(movie, sid), new_id()
            write_atomic(self.raw(mid, fid), data)
            scene["frames"].append(fid)
            if things is not None:
                scene["now"] = self._clean_things(things)
            if scene.get("now"):
                scene.setdefault("things", {})[fid] = scene["now"]
            self._save(movie)
        if cutout.ready():
            self.ahead.put((mid, fid))
        return movie

    def remove_frame(self, mid, sid, fid):
        with self.lock:
            movie = self.movie(mid)
            scene = self.scene(movie, sid)
            if fid in scene["frames"]:
                places = self.places(scene)
                del places[scene["frames"].index(fid)]
                scene["frames"].remove(fid)
                self._set_places(scene, places)
                scene.get("things", {}).pop(fid, None)
                self._save(movie)
                trash = self._dir(mid) / "trash"
                trash.mkdir(exist_ok=True)
                os.replace(self.raw(mid, fid), trash / f"{fid}.jpg")
            return movie

    def set_stage(self, mid, sid, data):
        with self.lock:
            movie = self.movie(mid)
            scene, fid = self.scene(movie, sid), new_id()
            write_atomic(self.raw(mid, fid), data)
            scene["stage"] = fid
            self._save(movie)
            return movie

    def set_background(self, mid, sid, bid, start=None):
        """Change the place from frame `start` up to where it next changes.

        Without `start`, change the place the scene is in now: all of the scene,
        or the part after its last change.
        """
        with self.lock:
            movie = self.movie(mid)
            if bid is not None:
                self.background(bid)
            scene = self.scene(movie, sid)
            frames, places = scene["frames"], self.places(scene)
            if not frames:
                scene["background"] = bid
            else:
                changes = [i for i in range(1, len(places)) if places[i] != places[i - 1]]
                if start is None:
                    first = changes[-1] if changes else 0
                elif start in frames:
                    first = frames.index(start)
                else:
                    raise Missing(start)
                last = min([i for i in changes if i > first], default=len(frames))
                places[first:last] = [bid] * (last - first)
                self._set_places(scene, places)
            self._save(movie)
            return movie

    def raw(self, mid, fid):
        return self._dir(mid) / "raw" / f"{check(fid)}.jpg"

    # ------------------------------------------------------- backgrounds
    def backgrounds(self):
        mine = sorted((self.root / "backgrounds").glob("*.jpg"), reverse=True)
        ready = sorted((HERE / "backgrounds").glob("*.jpg"))
        return [p.stem for p in mine + ready]

    def background(self, bid):
        check(bid)
        for folder in (self.root / "backgrounds", HERE / "backgrounds"):
            if (folder / f"{bid}.jpg").exists():
                return folder / f"{bid}.jpg"
        raise Missing(bid)

    def add_background(self, data):
        bid = new_id()
        write_atomic(self.root / "backgrounds" / f"{bid}.jpg", data)
        return bid

    # ------------------------------------------------------------ things
    def things(self):
        return [p.stem for p in sorted((self.root / "things").glob("*.png"), reverse=True)]

    def thing(self, tid):
        path = self.root / "things" / f"{check(tid)}.png"
        if not path.exists():
            raise Missing(tid)
        return path

    def add_thing(self, img):
        """Keep a picture of one thing, trimmed to the thing itself."""
        if img.ndim != 3 or img.shape[2] != 4 or (img[..., 3] < 128).mean() < 0.02:
            # Nothing was see-through after all: cut it out ourselves.
            img = img[..., :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if not cutout.ready():
                raise ValueError("no see-through background")
            img = np.dstack([img, np.uint8(vision.sharpen(cutout.careful(img)) * 255)])
        rows, cols = np.where(img[..., 3] > 24)
        if not len(rows):
            raise ValueError("an empty picture")
        img = img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        shrink = min(1, 1000 / max(img.shape[:2]))
        if shrink < 1:
            img = vision.resize_clear(img, shrink)
        tid = new_id()
        write_atomic(self.root / "things" / f"{tid}.png", cv2.imencode(".png", img)[1].tobytes())
        return tid

    # --------------------------------------------------- finished pictures
    @staticmethod
    def versions(scene):
        """A tag per frame that changes whenever its finished picture would."""
        h = hashlib.sha1(repr((LOOK, scene["stage"], cutout.ready())).encode())
        tags = []
        for fid, bid in zip(scene["frames"], Store.places(scene)):
            h.update(fid.encode())
            own = h.copy()
            own.update(repr(Store.placed(scene, bid) and bid).encode())
            if scene.get("things", {}).get(fid):
                own.update(json.dumps(scene["things"][fid]).encode())
            tags.append(own.hexdigest()[:12])
        return tags

    @staticmethod
    def placed(scene, bid):
        """Can this background be shown behind this scene's toys?"""
        return bool(bid and (cutout.ready() or scene["stage"]))

    def _guess(self, mid, fid):
        """The AI's idea of where the toys are in a raw picture, 0..1."""
        path = self._dir(mid) / "cache" / f"{fid}-toys.png"
        with self.guessing:
            if not path.exists():
                guess = cutout.careful(load(self.raw(mid, fid)))
                write_atomic(path, cv2.imencode(".png", np.uint8(guess * 255 + 0.5))[1].tobytes())
        return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255

    def _guess_ahead(self):
        """Find the toys while the kids set up the next picture."""
        while (task := self.ahead.get()) is not None:
            mid, fid = task
            try:
                self._guess(mid, fid)
            except Exception as e:  # e.g. thrown away meanwhile; picture() will retry
                print("could not look ahead:", repr(e))

    def _mask(self, mid, scene, i, entry, img):
        stage = None
        if scene["stage"]:
            stage = vision.warp(load(self.raw(mid, scene["stage"])), np.float64(entry["stage"]))
        if not cutout.ready():
            return vision.figure_mask(img, stage)
        guess = vision.warp(self._guess(mid, scene["frames"][i]), np.float64(entry["m"]))
        return vision.sharpen(guess) if stage is None else vision.combine(guess, img, stage)

    def picture(self, mid, sid, fid):
        """Path of the finished picture: steadied, with its background."""
        scene = self.scene(self.movie(mid), sid)
        if fid not in scene["frames"]:
            raise Missing(fid)
        i = scene["frames"].index(fid)
        path = self._dir(mid) / "cache" / f"{fid}-{self.versions(scene)[i]}.jpg"
        if not path.exists():
            with self.aligning:
                entry = self._align(mid, scene, i)
            data = jpeg(self._render(mid, scene, i, entry))
            for old in path.parent.glob(f"{fid}-*.jpg"):  # not the -toys.png
                old.unlink(missing_ok=True)
            write_atomic(path, data)
        return path

    def _render(self, mid, scene, i, entry):
        img = vision.warp(load(self.raw(mid, scene["frames"][i])), np.float64(entry["m"]))
        out = vision.crop(img)
        bid = self.places(scene)[i]
        if self.placed(scene, bid):
            mask = np.clip(vision.crop(self._mask(mid, scene, i, entry, img)), 0, 1)
            h, w = out.shape[:2]
            back = vision.fill(load(self.background(bid)), (w, h))
            out = vision.composite(out, mask, back)
        for t in scene.get("things", {}).get(scene["frames"][i], []):
            img = cv2.imread(str(self.thing(t["thing"])), cv2.IMREAD_UNCHANGED)
            out = vision.stick(out, img, t["x"], t["y"], t["size"], t["flip"])
        return out

    def _align(self, mid, scene, upto):
        """How to move frame `upto` so it lines up with the rest of its scene.

        Every frame is matched to an anchor (at first, the scene's first frame)
        rather than to its neighbour, so small errors never add up. A frame that
        matches no anchor becomes a new one and is left as it is.
        """
        path = self._dir(mid) / "cache" / f"align-{scene['id']}.json"
        try:
            saved = json.loads(path.read_text())
        except (OSError, ValueError):
            saved = {}
        done = saved.get("frames", []) if saved.get("for") == scene["stage"] else []
        keep = 0
        while keep < min(len(done), len(scene["frames"])) and done[keep]["id"] == scene["frames"][keep]:
            keep += 1
        if keep > upto:
            return done[upto]
        done = done[:keep]

        stage = load(self.raw(mid, scene["stage"])) if scene["stage"] else None
        anchors = {}

        def anchor(fid):
            if fid not in anchors:
                img, ignore = load(self.raw(mid, fid)), None
                if stage is not None:
                    entry = next(e for e in done if e["id"] == fid)
                    mask = vision.figure_mask(img, vision.warp(stage, np.float64(entry["stage"])))
                    ignore = cv2.dilate((mask > 0.1).astype(np.uint8), np.ones((25, 25), np.uint8))
                anchors[fid] = img, ignore
            return anchors[fid]

        for fid in scene["frames"][keep:upto + 1]:
            img, entry = load(self.raw(mid, fid)), None
            for known in [e for e in reversed(done) if e["anchor"]][:3]:
                base, ignore = anchor(known["id"])
                m = vision.find_bump(base, img, ignore)
                if m is not None:
                    entry = {"id": fid, "anchor": False, "m": m.tolist(), "stage": known["stage"]}
                    break
            if entry is None:
                m = vision.find_bump(img, stage) if stage is not None else None
                m = vision.IDENTITY if m is None else m
                entry = {"id": fid, "anchor": True, "m": vision.IDENTITY.tolist(), "stage": m.tolist()}
            done.append(entry)
        write_atomic(path, json.dumps({"for": scene["stage"], "frames": done}).encode())
        return done[upto]

    # ------------------------------------------------------------- saving
    def export(self, mid):
        movie = self.movie(mid)
        shots = [(s["id"], f) for s in movie["scenes"] for f in s["frames"]]
        if not shots:
            raise Missing("no pictures")
        with tempfile.TemporaryDirectory() as tmp:
            with ThreadPoolExecutor(4) as pool:
                pictures = pool.map(lambda shot: self.picture(mid, *shot), shots)
                for n, picture in enumerate(pictures):
                    os.symlink(picture.resolve(), f"{tmp}/{n:06d}.jpg")
            name = re.sub(r"[^\w \-]", "", movie["name"]).strip() or "Movie"
            target, n = self.root / f"{name}.mp4", 2
            while target.exists() and target.name != movie.get("saved"):
                target, n = self.root / f"{name} ({n}).mp4", n + 1
            part = self.root / f".{mid}.part.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-framerate", str(FPS),
                 "-i", f"{tmp}/%06d.jpg", "-r", "24", "-c:v", "libx264", "-crf", "18",
                 "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                 "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                 "-movflags", "+faststart", str(part)],
                check=True, capture_output=True, timeout=600)
            os.replace(part, target)
        with self.lock:
            movie = self.movie(mid)
            movie["saved"] = target.name
            self._save(movie)
        return target
