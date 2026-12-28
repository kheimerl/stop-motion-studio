"""Pictures made by Meshy (https://docs.meshy.ai). Needs an API key of your own.

Put the key in ~/.config/stop-motion-studio/meshy-key, or in MESHY_API_KEY.
Only the words that were typed or said are sent. Every picture costs credits.
"""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .painter import CannotPaint

BASE = "https://api.meshy.ai/openapi/v2"
MODEL = "nano-banana-3"
KEY_FILE = Path.home() / ".config" / "stop-motion-studio" / "meshy-key"
AGENT = "stop-motion-studio"

PLACE = """A backdrop for a stop-motion film, seen from eye level, filling the whole \
frame. The ground fills the lowest quarter and the lower middle is fairly calm, because \
figures will stand in front of it. No writing. Cinematic and naturalistic unless another \
style is asked for. The backdrop shows: """
THING = """One single object or character, whole and centred, seen from the front, evenly \
lit, on a plain empty background with no shadow, no ground and no writing: """


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None  # never carry the key to another address


_api = urllib.request.build_opener(_NoRedirects)


def key():
    try:
        return os.environ.get("MESHY_API_KEY") or KEY_FILE.read_text().strip()
    except OSError:
        return ""


def _call(path, body=None):
    """One API request. Returns the task and how long to wait before asking again."""
    request = urllib.request.Request(
        BASE + path, None if body is None else json.dumps(body).encode(),
        {"Authorization": "Bearer " + key(), "Content-Type": "application/json", "User-Agent": AGENT})
    try:
        with _api.open(request, timeout=30) as r:
            wait = r.headers.get("Retry-After") or "5"
            return json.load(r), min(int(wait), 15) if wait.isdigit() else 5
    except urllib.error.HTTPError as e:
        why = {401: "meshy-key", 403: "meshy-key", 402: "meshy-credits"}.get(e.code, "paint")
        raise CannotPaint(f"Meshy answered {e.code}: {e.read(500).decode(errors='replace')}", why)
    except (OSError, ValueError) as e:
        raise CannotPaint(f"could not reach Meshy: {e}")


def _make(prompt, patience=240, **options):
    if not key():
        raise CannotPaint("no Meshy key", "meshy-key")
    task, wait = _call("/text-to-image", {"ai_model": MODEL, "prompt": prompt, **options})
    end = time.monotonic() + patience
    while task["status"] in ("PENDING", "IN_PROGRESS"):
        if time.monotonic() > end:
            raise CannotPaint("Meshy took too long")
        time.sleep(wait)
        task, wait = _call("/tasks/" + task["id"])
    if task["status"] != "SUCCEEDED":
        error = task.get("task_error") or {}
        refused = error.get("code") == "provider_content_refused"
        raise CannotPaint(f"Meshy task {task['status']}: {error}", "refused" if refused else "paint")
    try:  # the picture's own address is already signed, so the key stays home
        address = task["output"]["image_urls"][0]
        request = urllib.request.Request(address, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(request, timeout=60) as r:
            return r.read(40_000_000)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        raise CannotPaint(f"could not fetch Meshy's picture: {e}")


def place(wish):
    return _make(PLACE + wish, aspect_ratio="16:9", background="opaque")


def thing(wish):
    return _make(THING + wish, aspect_ratio="1:1", background="transparent")
