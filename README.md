# Stop Motion Studio

A very simple stop-motion app for kids and a HUE HD camera.

    ./stop-motion-studio

- **📷 or the space bar** takes a picture. The ghost shows where the toys were last time.
- **Oops** takes away the last picture. Tap any small picture to throw that one away.
- **Place** puts the scene somewhere else: a ready-made place, a photographed
  drawing, or something Claude paints. The camera view shows it straight away.
- **Things** adds something made up, like a dragon. Drag it anywhere on the camera view.
  It stays there in every picture until it is moved, so moving it a little between
  pictures brings it to life. Things are always in front of the toys.
- To switch places partway through a scene, tap the picture where it should change and
  press **New place from here**. Places can be swapped at any time, even in old movies.
- **New scene** adds to the same movie. Tap a scene to add more pictures to it.
- **Save** makes an MP4.
- **🗑️** on the home screen throws a movie away. To get it back, move its folder from
  `~/Videos/StopMotion/trash` up into `~/Videos/StopMotion`. Saved MP4s are kept.

## Good to know

- Everything lives in `~/Videos/StopMotion`: one folder per movie, plus the MP4s.
  Photos are never changed, and thrown-away ones go to the movie's `trash` folder.
- Small camera bumps are removed by lining up the *background*. That needs something
  with detail to stay in view around the toys; on completely plain paper there is
  nothing to line up, so pictures are left as they are. A few patterned stickers near
  each corner of the paper fix that, and Places hides them.
- AI models on this computer find the toys, so any backdrop works, though a calm one
  works better. With `sudo apt install intel-opencl-icd` the live view runs on an Intel
  graphics chip, which is smoother; otherwise it uses the processor. The live view uses a quick rough model and finished pictures use
  two careful ones. If a toy goes missing or part of the room shows up, use "Take a
  picture of the empty stage" in Places, and retake it if the stage or light changes.
- 🎤 next to a text box lets kids say it instead. It uses the microphone chosen in
  Ubuntu's Settings; speech becomes text on this computer and the sound isn't kept.
- "Ask Meshy" appears once there is a [Meshy](https://www.meshy.ai) API key, which needs
  a paid plan (Pro or higher). Make one at <https://www.meshy.ai/developers/keys>, then:

      mkdir -p ~/.config/stop-motion-studio
      nano ~/.config/stop-motion-studio/meshy-key    # paste the key, save
      chmod 600 ~/.config/stop-motion-studio/meshy-key

  Every picture it makes uses credits. Only the words in the box are sent. The model is
  `MODEL` in `studio/meshy.py`.
- "Ask Claude" runs the `claude` command with your account and sends only the
  words in the box. Everything else stays on this computer.
- The movie speed is `FPS` in `studio/store.py`.

## Setting up again

    python3 -m venv --system-site-packages .venv
    .venv/bin/pip install "opencv-python-headless<4.12" onnxruntime openvino faster-whisper
    .venv/bin/python -m studio.cutout   # gets the AI models, 360 MB
    .venv/bin/python -m studio.voice    # gets the speech model, 460 MB

Also needs `ffmpeg`, and Ubuntu's `python3-gi` and `gir1.2-rsvg-2.0` for Claude's paintings.

Tests: `.venv/bin/python -m pytest tests`. To try it without a camera:
`./stop-motion-studio --fake-camera --port 8799 --movies /tmp/try`.

## License

[MIT](LICENSE). The AI models are downloaded separately and have their own terms.
