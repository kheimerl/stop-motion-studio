"""Talking instead of typing.

Speech is turned into words by a model on this computer. The sound is never
written to disk or sent anywhere. Get the model with
    .venv/bin/python -m studio.voice
"""
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

try:
    from faster_whisper import WhisperModel, download_model
    from faster_whisper.vad import VadOptions, get_speech_timestamps
except ImportError:
    WhisperModel = None

MODEL = Path(__file__).parent.parent / "models" / "whisper-small.en"
RATE = 16000
PAUSE = 1.3      # this many quiet seconds after talking means "finished"
PATIENCE = 7.0   # give up if nobody says anything
LONGEST = 20.0


class NoMicrophone(Exception):
    pass


def ready():
    return WhisperModel is not None and (MODEL / "model.bin").exists()


class Listener:
    def __init__(self, microphone="default"):
        self.microphone = microphone
        self.state = "off"  # off, listening, thinking
        self._turn = threading.Lock()
        self._loading = threading.Lock()
        self._stop = threading.Event()
        self._cancel = False
        self._model = None

    def stop(self, cancel=False):
        """Finish early: with the words so far, or without any."""
        self._cancel = self._cancel or cancel
        self._stop.set()

    def listen(self):
        """Wait for somebody to say something and return it as text."""
        self.stop(cancel=True)  # a new request replaces an old one
        with self._turn:
            self._stop.clear()
            self._cancel = False
            threading.Thread(target=self._get_model, daemon=True).start()
            try:
                self.state = "listening"
                sound = self._record()
                self.state = "thinking"
                return "" if sound is None or self._cancel else self.words(sound)
            finally:
                self.state = "off"

    def _get_model(self):
        with self._loading:
            if self._model is None:
                self._model = WhisperModel(str(MODEL), device="cpu", compute_type="int8", cpu_threads=6)
            return self._model

    def words(self, sound):
        parts, _ = self._get_model().transcribe(
            sound, language="en", beam_size=5, condition_on_previous_text=False,
            without_timestamps=True)
        text = " ".join(p.text.strip() for p in parts if p.no_speech_prob < 0.8)
        return re.sub(r"\s+", " ", text).strip(" .,!?-")

    def _record(self):
        """Record until the talking stops. None if there wasn't any."""
        proc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-f", "pulse", "-fragment_size", "3200", "-i", self.microphone,
             "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        data, done = bytearray(), threading.Event()

        def read():
            while chunk := proc.stdout.read(4096):
                data.extend(chunk)
            done.set()
        threading.Thread(target=read, daemon=True).start()

        options = VadOptions(min_silence_duration_ms=300, min_speech_duration_ms=200)
        start, spoken = time.monotonic(), []
        try:
            while not self._stop.wait(0.2):
                ended = done.is_set()
                sound = np.frombuffer(bytes(data[:len(data) // 2 * 2]), np.int16).astype(np.float32) / 32768
                length = len(sound) / RATE
                spoken = get_speech_timestamps(sound, options) if length > 0.5 else []
                quiet = length - spoken[-1]["end"] / RATE if spoken else 0
                if ended and not len(sound):
                    raise NoMicrophone()
                if ended or quiet > PAUSE or length > LONGEST:
                    break
                if not spoken and time.monotonic() - start > PATIENCE:
                    if not len(sound):
                        raise NoMicrophone()
                    break
        finally:
            proc.kill()
            proc.wait()
        if self._stop.is_set() and not self._cancel:  # "I'm done": check what we have
            sound = np.frombuffer(bytes(data[:len(data) // 2 * 2]), np.int16).astype(np.float32) / 32768
            spoken = get_speech_timestamps(sound, options) if len(sound) else []
        if not spoken or self._cancel:
            return None
        edge = RATE // 3
        return sound[max(0, spoken[0]["start"] - edge):spoken[-1]["end"] + edge]


if __name__ == "__main__":
    download_model("small.en", output_dir=str(MODEL))
    print("the speech model is ready")
