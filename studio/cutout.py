"""Finding the toys in a picture with small AI models, like a video call does.

The models run on this computer; no picture is sent anywhere. Get them with
    .venv/bin/python -m studio.cutout
"""
import hashlib
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None
try:
    import openvino
except ImportError:
    openvino = None

MODELS = Path(__file__).parent.parent / "models"
SOURCE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
IMAGENET = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# file: (input size, mean, std, threads, sha256)
KNOWN = {
    "isnet-general-use.onnx": (1024, (0.5, 0.5, 0.5), (1, 1, 1), 6, "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"),
    "u2net.onnx": (320, *IMAGENET, 6, "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"),
    "u2netp.onnx": (320, *IMAGENET, 6, "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"),
}
CAREFUL = ("isnet-general-use.onnx", "u2net.onnx")  # they miss different things
QUICK = "u2netp.onnx"

_loaded, _loading = {}, threading.Lock()


def ready(careful=True):
    names = CAREFUL if careful else (QUICK,)
    return ort is not None and all((MODELS / n).exists() for n in names)


def _session(name):
    with _loading:
        if name not in _loaded:
            options = ort.SessionOptions()
            options.intra_op_num_threads = KNOWN[name][3]
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            _loaded[name] = ort.InferenceSession(str(MODELS / name), options,
                                                 providers=["CPUExecutionProvider"])
        return _loaded[name]


def _graphics(name):
    """A way to run the model on an Intel graphics chip, or None."""
    key = "graphics " + name
    with _loading:
        if key not in _loaded:
            _loaded[key] = None
            try:
                core = openvino.Core()
                if "GPU" in core.available_devices:
                    core.set_property({"CACHE_DIR": str(MODELS / "cache")})  # starts faster next time
                    model = core.compile_model(str(MODELS / name), "GPU", {
                        "PERFORMANCE_HINT": "LATENCY",
                        "INFERENCE_PRECISION_HINT": "f32"})  # its usual shortcut loses parts of toys
                    _loaded[key] = model
            except Exception as e:  # no OpenVINO or no driver: the processor will do
                print("not using the graphics chip:", str(e)[:200])
        return _loaded[key]


def _run(name, img, graphics=False):
    size, mean, std = KNOWN[name][:3]
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    x = ((x - np.float32(mean)) / np.float32(std)).transpose(2, 0, 1)[None]
    model = _graphics(name) if graphics else None
    if model:
        y = model.create_infer_request().infer({0: x})[0].squeeze()
    else:
        session = _session(name)
        y = session.run(None, {session.get_inputs()[0].name: x})[0].squeeze()
    # These models always stretch their answer to 0..1 somewhere; when even the
    # best spot is unconvincing there is nothing in the picture.
    top = float(y.max())
    if top < 0.3:
        return np.zeros(img.shape[:2], np.float32)
    y = np.clip((y - y.min()) / (top - y.min() + 1e-6), 0, 1)
    return cv2.resize(y, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def careful(img):
    """0..1 guess of what is a toy, for finished pictures. Takes a second or two."""
    return (_run(CAREFUL[0], img) + _run(CAREFUL[1], img)) / 2


def quick(img):
    """The same but rougher and fast enough for the live view."""
    return _run(QUICK, img, graphics=True)


def warm_up():
    """Load the quick model now, so the first live view needn't wait for it."""
    if ready(careful=False):
        quick(np.zeros((720, 1280, 3), np.uint8))


def download():
    MODELS.mkdir(exist_ok=True)
    for name, (*_, digest) in KNOWN.items():
        path = MODELS / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        print("getting", name)
        with urllib.request.urlopen(SOURCE + name, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{name} is not the file we expected; not using it")
        path.write_bytes(data)
    print("models are ready")


if __name__ == "__main__":
    download()
