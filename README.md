# Multimodal Deepfake Detection

A Streamlit app that screens **images**, **audio** and **video** for signs of being AI-generated,
using two independently pretrained models from Hugging Face. B.Tech final-year project.

> Outputs are model scores, not proof. **This project has not measured the accuracy of either
> model**, and no accuracy figures are claimed.

## What it does

| Input | Model | How it is used |
|---|---|---|
| Image | [`dima806/deepfake_vs_real_image_detection`](https://huggingface.co/dima806/deepfake_vs_real_image_detection) | transformers + PyTorch (CPU). FAKE when P(fake) >= 0.50. The fake class is found from the model's own label names. |
| Audio | [`Tamarillo/voice-deepfake-guard-tiny-en`](https://huggingface.co/Tamarillo/voice-deepfake-guard-tiny-en) | ONNX Runtime (CPU), INT8 file. 16 kHz mono, first 4 s, temperature-calibrated softmax (T = 1.9134). FAKE when P(fake) >= 0.31. Label 0 = fake, 1 = real. |
| Video | both of the above | **Frame-based screening.** Up to 8 evenly spaced frames go to the image model; the soundtrack goes to the audio model. |

**Video results are shown separately for frames and audio. They are never averaged or fused into one
score**, because the models and thresholds differ. There is no lip-sync check.

## Project layout

```
streamlit_app.py          Streamlit UI (Image / Audio / Video tabs)
detector/config.py        settings and constants (environment-overridable)
detector/image.py         image detector
detector/audio.py         audio detector
detector/media.py         frame and audio extraction from video (no models)
detector/video.py         video screening built from the three modules above
tests/                    test suites (see "Tests")
requirements.txt          runtime dependencies
requirements-dev.txt      adds pytest and onnx
.streamlit/config.toml    upload limit (100 MB)
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The first analysis of each type downloads its model from Hugging Face (internet needed once; files are
cached afterwards).

## Settings (environment variables, all optional)

| Variable | Default | Meaning |
|---|---|---|
| `IMAGE_THRESHOLD` | 0.5 | FAKE when image P(fake) >= this |
| `AUDIO_THRESHOLD` | 0.31 | FAKE when audio P(fake) >= this (model card value) |
| `IMAGE_MODEL_ID`, `AUDIO_MODEL_ID` | models above | use another model or a local folder |
| `IMAGE_REVISION`, `AUDIO_REVISION` | latest | pin a Hugging Face commit for reproducible results |
| `IMAGE_FAKE_LABEL` | auto | name of the fake class if auto-detection fails |
| `AUDIO_ONNX_FILE` | `onnx/model_quantized.onnx` | ONNX file inside the audio model repository |
| `VIDEO_MAX_FRAMES` | 8 | frames scored per video |
| `VIDEO_MAX_SECONDS` | 300 | longest accepted video |
| `VIDEO_MAX_UPLOAD_MB` | 100 | largest accepted video file |

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q                                    # mocked + toy-model tests, no internet needed
RUN_REAL_MODEL_TESTS=1 pytest -q -s          # also downloads and runs the REAL pretrained models
```

Test groups are labelled inside each file:

* **Mocked**: stand-in models return fixed values. They check maths, label mapping, thresholds and error handling.
* **Real files / toy models**: real WAV/MP3/MP4 decoding, and tiny randomly initialised models loaded through
  the real loading code. They test plumbing, **not** detection quality.
* **Real pretrained** (opt-in, `RUN_REAL_MODEL_TESTS=1`): the actual Hugging Face models. These assert output
  structure only (valid probabilities). Set `REAL_IMAGE_SAMPLE` / `FAKE_IMAGE_SAMPLE`, `REAL_AUDIO_SAMPLE` /
  `FAKE_AUDIO_SAMPLE` or `REAL_VIDEO_SAMPLE` to also print results on your own files.

Test results: _fill in after running on your machine (paste the `pytest` summary line here)._

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub (public, or private with Streamlit access).
2. On share.streamlit.io choose **Create app**, select the repository, branch `main`, and main file `streamlit_app.py`.
3. Under *Advanced settings* choose Python 3.11 or 3.12.
4. Deploy. The first analysis downloads the models, so expect a slow first run.

A `packages.txt` should not be needed, because `opencv-python-headless` and `imageio-ffmpeg` ship their own binaries (not yet tested on Streamlit Cloud; if the build reports a missing system library, add it to a `packages.txt`).

## Limitations

* The pretrained models were trained by their authors on data this project has not audited.
  Different generators, heavy compression, low light, noise or very short clips may give unreliable scores.
* The audio model scores only the first 4 seconds and is labelled English (`-en`).
* Video screening samples at most 8 frames, so brief manipulated segments can be missed.
* Thresholds (0.50 image, 0.31 audio) are starting points, not tuned on this project's data.

## Licences and credits

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This project was started from ideas in
[GaneshDeshmukh05/Multimodal_Deepfake_Detection](https://github.com/GaneshDeshmukh05/Multimodal_Deepfake_Detection);
its trained TensorFlow models are not used here.
