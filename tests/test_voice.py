"""Voice input, with a recording (computer-made) in place of a microphone."""
import os
import shutil
import threading
import time

import pytest

from studio import voice

pytestmark = pytest.mark.skipif(not voice.ready(), reason="speech model not downloaded")
CLIP = os.path.abspath("tests/candy-castle.wav")


@pytest.fixture
def mic(tmp_path, monkeypatch):
    """Replace ffmpeg's microphone with a sound made by an ffmpeg filter."""
    real = shutil.which("ffmpeg")

    def use(sound):
        exe = tmp_path / "ffmpeg"
        exe.write_text("#!/bin/sh\n" + (sound if sound.startswith("exit") else
                       f"exec {real} -loglevel error -nostdin -re {sound} -ac 1 -ar 16000 -f s16le -") + "\n")
        exe.chmod(0o755)
        monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
        return voice.Listener()
    return use


HISS = "anoisesrc=r=22050:a=0.004:d=60"
TALK = f"-i {CLIP} -f lavfi -i {HISS} -filter_complex '[0]adelay=700,apad[a];[a][1]amix=duration=shortest:normalize=0'"


def test_it_stops_by_itself_and_writes_down_the_words(mic):
    ear, start = mic(TALK), time.monotonic()
    assert ear.listen().lower() == "a candy castle in the clouds"
    assert time.monotonic() - start < 12
    assert ear.state == "off"


def test_silence_gives_no_words(mic, monkeypatch):
    monkeypatch.setattr(voice, "PATIENCE", 2.0)
    assert mic(f"-f lavfi -i {HISS}").listen() == ""


def test_closing_the_box_stops_listening(mic):
    ear, got = mic(TALK), []
    t = threading.Thread(target=lambda: got.append(ear.listen()))
    t.start()
    time.sleep(1.2)
    assert ear.state == "listening"
    ear.stop(cancel=True)
    t.join(2)
    assert got == [""] and ear.state == "off"
    ear._get_model()  # let it finish loading before Python exits


def test_no_microphone_is_reported(mic):
    with pytest.raises(voice.NoMicrophone):
        mic("exit 1").listen()
