# Third-party notices

This project downloads and uses third-party models and depends on open-source libraries. It does not
redistribute their weights or source in this repository. **Licence entries below are what each project
declares; confirm them on the linked pages before you submit or publish.**

## Pretrained models (downloaded at run time from Hugging Face)

| Model | Used for | Declared licence | Link |
|---|---|---|---|
| dima806/deepfake_vs_real_image_detection | image detection | Apache-2.0 | https://huggingface.co/dima806/deepfake_vs_real_image_detection |
| Tamarillo/voice-deepfake-guard-tiny-en | audio detection | Apache-2.0 | https://huggingface.co/Tamarillo/voice-deepfake-guard-tiny-en |

The model authors, not this project, trained these models. This project did not train, fine-tune or
evaluate them, and the datasets they were trained on were not reviewed here; their model cards list
any further terms. Preprocessing and decision rules follow each model card (audio: 16 kHz mono,
normalisation, temperature 1.9134, threshold 0.31).

## Libraries (installed through requirements.txt)

| Package | Typical licence |
|---|---|
| Streamlit | Apache-2.0 |
| PyTorch | BSD-3-Clause style |
| Hugging Face Transformers, huggingface_hub | Apache-2.0 |
| ONNX Runtime | MIT |
| NumPy, pandas | BSD-3-Clause |
| Pillow | MIT-CMU (HPND) |
| opencv-python-headless | MIT (packaging); OpenCV itself Apache-2.0; wheels bundle FFmpeg libraries |
| imageio-ffmpeg | BSD-2-Clause; bundles an FFmpeg binary (LGPL or GPL depending on the build) |
| pytest, onnx (development only) | MIT, Apache-2.0 |

## Website assets

| Asset | Source | Licence |
|---|---|---|
| Inter typeface | loaded from Google Fonts at run time | SIL Open Font License 1.1 |
| Icon shapes in `ui/icons.py` | drawn in the style of, and in part adapted from, Lucide (https://lucide.dev) | ISC |

FFmpeg is used only as a separate executable and library for decoding uploaded media.

## Reference project

Initial ideas and the three-modality layout came from
https://github.com/GaneshDeshmukh05/Multimodal_Deepfake_Detection . Check that repository's LICENSE
file for its terms. Its trained TensorFlow models and datasets are not used in this version.
