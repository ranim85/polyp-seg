# Polyp Segmentation in Colonoscopy (SegFormer / U-Net / U-Net++)

Computer Vision project, 3rd year engineering cycle, group 02 ING GL.
Authors: Ranim Rtimi, Nour Elhouda Louhichi.

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX">
  <img src="https://img.shields.io/badge/ONNX%20Runtime-0078D4?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Albumentations-CC0000?style=for-the-badge" alt="Albumentations">
  <img src="https://img.shields.io/badge/segmentation--models--pytorch-6A1B9A?style=for-the-badge" alt="segmentation-models-pytorch">
  <img src="https://img.shields.io/badge/FFmpeg-007808?style=for-the-badge&logo=ffmpeg&logoColor=white" alt="FFmpeg">
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="MIT License">
</p>

> **Research prototype.** This is not a medical device and must not be used for diagnosis or any clinical purpose.

Three segmentation models are trained on Kvasir-SEG, then tested on three external datasets that were never seen during training. An interactive Gradio app segments images and videos, compares all three models side by side, and can run on PyTorch or ONNX Runtime.

---

## Demo video

https://github.com/user-attachments/assets/9d23426b-786d-4ccf-9d87-834a2dbfdb0e

The video shows the three tabs of the app: single-image segmentation, multi-model comparison (with ground truth, Dice and IoU), and video segmentation.

Full-quality version: [docs/demo/app_demo.mp4](docs/demo/app_demo.mp4)

## Screenshots

**Single-image segmentation:** SegFormer outlines a small round polyp and a large lesion.

![Single-image segmentation](docs/images/app_segmentation.png)

**Multi-model comparison:** the same CVC-ClinicDB image goes through all three models and is scored against the ground truth. At a 0.50 threshold U-Net++ reaches Dice 0.934, while SegFormer adds a false positive near a light reflection (Dice 0.707).

<p align="center">
  <img src="docs/images/app_comparison.png" width="49%" alt="Multi-model comparison, threshold 0.50">
  <img src="docs/images/app_comparison_2.png" width="49%" alt="Multi-model comparison on a larger polyp">
</p>

**Video segmentation:** 569 frames processed with SegFormer at 25.9 FPS end to end.

![Video segmentation](docs/images/app_video.png)

---

## Models

| Run name | Architecture | Encoder | Input size |
|---|---|---|---|
| `segformer_b2` | SegFormer | MiT-B2 | 352 × 352 |
| `unet_r34` | U-Net | ResNet-34 | 352 × 352 |
| `unetpp_r34` | U-Net++ | ResNet-34 | 352 × 352 |

All encoders are pre-trained on ImageNet (via `segmentation-models-pytorch`).

## Results

Mean Dice on the four datasets (threshold 0.5, Tesla T4 GPU). Only Kvasir-SEG was used for training; the three other datasets were never seen during training or model selection.

| Model | Kvasir-SEG (test, 100) | CVC-ClinicDB (612) | CVC-ColonDB (380) | ETIS-Larib (196) |
|---|---|---|---|---|
| segformer_b2 | 0.900 | **0.864** | **0.766** | **0.738** |
| unet_r34 | **0.912** | 0.838 | 0.681 | 0.677 |
| unetpp_r34 | 0.909 | 0.849 | 0.688 | 0.669 |

The three models are on par on Kvasir-SEG. On the external datasets SegFormer leads, and the gap grows as the images differ more from the training set (+0.03 on ClinicDB, +0.08 on ColonDB, +0.06 on ETIS against U-Net). On CVC-ColonDB the 95% confidence intervals of SegFormer (0.739–0.792) and U-Net (0.645–0.717) do not overlap.

Detailed results on **ETIS-Larib**, the hardest dataset:

| Model | Dice (95% CI) | IoU | Sensitivity | Precision | Dice < 0.5 | ms/img | FPS | Params (M) |
|---|---|---|---|---|---|---|---|---|
| segformer_b2 | **0.738** (0.695–0.776) | **0.649** | **0.841** | 0.693 | **15.3 %** | 16.1 | 62 | 24.7 |
| unet_r34 | 0.677 (0.628–0.726) | 0.608 | 0.726 | **0.810** | 24.5 % | **10.3** | **97** | 24.4 |
| unetpp_r34 | 0.669 (0.618–0.716) | 0.590 | 0.747 | 0.757 | 24.5 % | 20.1 | 50 | 26.1 |

The full tables (IoU, sensitivity, precision, latency) for every dataset are in [`results/`](results/).

**Main takeaway:** SegFormer gives the best generalisation and the highest sensitivity. U-Net is the fastest model with the highest precision.

### ONNX export

All three models are exported to ONNX and checked against PyTorch: the largest logit difference is about 1e-4 and the masks match 100 % on the validation images. Model alone, batch 1, 352 × 352:

| Model | PyTorch CPU | PyTorch GPU (T4) | ONNX CPU |
|---|---|---|---|
| segformer_b2 | 470 ms | 16.0 ms | 354 ms |
| unet_r34 | 376 ms | 9.8 ms | 281 ms |
| unetpp_r34 | 924 ms | 18.1 ms | 676 ms |

---|---|---|---|
| segformer_b2 | 509 ms | 22 ms | 390 ms |
| unet_r34 | 445 ms | 10.5 ms | 324 ms |

---

## Project structure

```
polyp-seg/
├── README.md
├── requirements.txt
├── app.py                          # Gradio app (image / multi-model comparison / video)
├── Lancer_projet_local.ipynb       # one-click local run (Windows / Linux / macOS)
├── Lancer_projet_polypes.ipynb     # one-click run on Google Colab
├── src/
│   ├── dataset.py                  # PyTorch Dataset + preprocessing + augmentations
│   ├── infer.py                    # Predictor (PyTorch / ONNX) + overlay
│   ├── losses.py                   # training losses
│   └── metrics.py                  # Dice, IoU, sensitivity, precision
├── scripts/
│   ├── download_data.py            # downloads Kvasir-SEG (or explains manual download)
│   ├── make_splits.py              # reproducible 80/10/10 split (fixed seed 42)
│   ├── env_info.py                 # Python / PyTorch / CUDA versions
│   ├── check_shapes.py             # U-Net tensor shapes (for the diagram)
│   ├── train.py                    # training (SegFormer, U-Net, U-Net++)
│   ├── evaluate.py                 # metrics + 95% bootstrap CI on a dataset
│   ├── export_onnx.py              # ONNX export + PyTorch/ONNX consistency check
│   ├── make_video.py               # segmented demo video (H.264)
│   └── prepare_external.py         # converts CVC-ClinicDB / CVC-ColonDB / ETIS-Larib
├── runs/                           # trained weights (not versioned)
│   ├── segformer_b2/best.pt
│   ├── unet_r34/best.pt
│   └── unetpp_r34/best.pt
├── splits/                         # train.txt / val.txt / test.txt
├── results/                        # evaluation tables
├── docs/
│   ├── demo/
│   │   ├── app_demo.mp4            # full application walkthrough
│   │   └── app_demo_small.mp4      # compressed version (embedded above)
│   └── images/                     # screenshots shown in this README
│       ├── app_segmentation.png
│       ├── app_comparison.png
│       ├── app_comparison_2.png
│       └── app_video.png
├── data/                           # (not versioned)
│   ├── kvasir-seg/{images,masks}/
│   └── brut/                       # raw external datasets, unzipped
│       ├── CVC-ClinicDB/
│       ├── CVC-ColonDB/
│       └── ETIS-LaribPolypDB/
└── onnx/                           # created by the ONNX export step (not in the repo)
```

---

## Quick start

### Option A: local notebook (recommended)

1. Install PyTorch for your machine (https://pytorch.org/get-started/locally):
   ```bash
   # NVIDIA GPU
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   # CPU only
   pip install torch torchvision
   ```
2. Put the files in place as shown in the structure above (`runs/`, `splits/`, `data/`).
3. Open `Lancer_projet_local.ipynb` from the `polyp-seg/` folder and click **Run All**.
   The notebook:
   - installs the dependencies
   - prepares the external datasets
   - exports to ONNX
   - starts the app at **http://127.0.0.1:7860**

### Option B: Google Colab

Open `Lancer_projet_polypes.ipynb`, select **Runtime → Change runtime type → GPU (T4)**, then **Run all**. The last cell prints a public `https://….gradio.live` link.

### Option C: command line

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/env_info.py
python scripts/download_data.py                       # or manual download (see below)
python scripts/make_splits.py
python scripts/check_shapes.py
python -m src.dataset                                 # sanity check of the dataset

python scripts/train.py --help                        # training options
python scripts/evaluate.py --runs runs/segformer_b2 runs/unet_r34 runs/unetpp_r34 \
       --data_dir data/kvasir-seg --split test --name kvasir_test
python scripts/export_onnx.py --run runs/segformer_b2 --out_dir onnx \
       --data_dir data/kvasir-seg --split val

python app.py --default_run segformer_b2 --examples_dir data/kvasir-seg/images --onnx_dir onnx
# add --share for a temporary public link
```

---

## The Gradio app

| Tab | What it does |
|---|---|
| **Single segmentation** | Pick one model and an engine (PyTorch or ONNX), set the threshold and overlay opacity. Shows the overlay, the mask, the detected area and the inference time. |
| **Multi-model comparison** | The same image goes through all three models. An optional ground-truth mask adds Dice and IoU per model to the summary table. |
| **Video segmentation** | Frame-by-frame segmentation of a colonoscopy video, with a frame limit and frame skipping. Exported as H.264 MP4, with mean latency and FPS. |

If a model has no `.onnx` file, the app falls back to PyTorch automatically.

---

## Data

| Dataset | Role | Note |
|---|---|---|
| Kvasir-SEG | train / validation / test | 1000 images + masks, 80/10/10 split (seed 42) |
| CVC-ClinicDB | generalisation test | 612 images (384 × 288) |
| CVC-ColonDB | generalisation test | 380 images (574 × 500) |
| ETIS-Larib | generalisation test | 196 images (1225 × 966) |

**Licences: check the official page of each dataset and cite it in part 4 of the report.**

Expected layout for Kvasir-SEG:

```
data/kvasir-seg/images/*.jpg
data/kvasir-seg/masks/*.jpg
```

Put the external datasets, unzipped, in `data/brut/`. Each folder name must contain `ClinicDB`, `ColonDB` or `ETIS`. `scripts/prepare_external.py` converts them to the same `images/` + `masks/` layout.

## Preprocessing choices

- Resize to 352 × 352. This size is divisible by 32, as the 5 downsampling stages of the encoder require.
- ImageNet mean/std normalisation, because the encoders are pre-trained on ImageNet.
- Masks are resized with nearest-neighbour interpolation, then binarised at a threshold of 127.
- Augmentations, training only:
  - flips and 90° rotation
  - shift/scale/rotate
  - brightness/contrast and hue changes
  - light blur
- No augmentation on validation or test data.

## Evaluation protocol

- Metrics are computed per image, then averaged: Dice, IoU, sensitivity, precision, and the share of images with Dice < 0.5.
- 95% confidence interval on Dice by bootstrap.
- Latency is measured end to end, on the same GPU (Tesla T4) for every model.
- External datasets are used **only for testing**, never for training or model selection.

---

## Disclaimer

This project was built for a university course. The models have not been clinically validated. Do not use them to make any medical decision.

## License

Code released under the [MIT License](LICENSE). Datasets and trained weights are not covered: see the notices in the LICENSE file.
