# Agamotto

Agamotto extracts roads from aerial images and shows how a flood could affect the predicted road network. Upload an image to get a binary road mask, add a flood mask to highlight submerged roads, and pick two points to see whether the remaining roads connect. The Streamlit app also processes folders in one batch and compares aligned before and after photos.

## Quick start

Use Python 3.12. From the project root, create an environment, install dependencies, and start the app. These commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. Open [the local app](http://127.0.0.1:8501).

- **Try the interface** by choosing **Built-in sample**. It uses a synthetic aerial image and reference road mask, so you can try routing without model weights.
- **Run predictions on your own images** with a model selection report and its matching PyTorch checkpoint. The app looks for `artifacts/road-model-selection.json` and loads the weights at `winner.checkpoint`. Relative checkpoint paths resolve from the report’s directory. If you copy a report that contains an absolute path from another machine, update `winner.checkpoint` to point to the local weights. The training commands below generate both files.
- **Configure inference** with `AGAMOTTO_SELECTION` to use another report and `AGAMOTTO_DEVICE` to select `auto`, `cpu`, or `cuda`. Restart Streamlit after replacing a report or checkpoint at the same path. With the dependencies and weights installed locally, inference works offline.

The supplied dataset, selection reports, model weights, and generated analysis files are local artifacts excluded from Git. A fresh clone includes the app and its synthetic sample.

## Workflows

### Extract roads and plan a route

1. Choose **Upload images**, add one or more RGB JPG or PNG aerial images, and click **Extract roads**.
2. Optionally upload a same-size PNG flood mask. White pixels mark water. With multiple images, use distinct image stems and names such as `test_001.jpg` and `test_001_flood.png`. The app pairs a single image and a single mask automatically.
3. Select an image to inspect. The app shows road coverage and a binary road mask at the original dimensions. The standard overlay marks predicted roads in cyan. With a flood mask, green marks predicted roads outside water and red marks predicted submerged roads. **Usable roads** is the share of predicted road pixels outside water.
4. Enable **Plan a route** and click near a road to set each endpoint. The app snaps the clicks to the nearest eligible centerline within range and reports route length in pixels. Replacing a flood mask recalculates the route using the existing road prediction.

Each binary PNG uses `255` for predicted roads and `0` for background. Download a single mask or download the masks for an image batch as a ZIP.

### Process two folders in one batch

Choose **Upload folders**. Select your aerial folder under **Aerial image folder** and, if available, the mask folder under **Flood mask folder (optional)**. Put each mask in the same relative subfolder as its image and use the image stem followed by `_flood.png`. This example includes two images and one mask.

```text
flood/
  east/
    test_001.jpg
    test_002.jpg
mask/
  east/
    test_001_flood.png
```

In this example, the mask is applied to `test_001.jpg`, and `test_002.jpg` is treated as dry. The same convention works for `.jpeg` and `.png` aerial images. Exact filename matches are also accepted as a fallback.

Click **Process all images**, then **Download all output images**. The `agamotto_results.zip` archive preserves subfolders under `overlays/` and `road_masks/`. If a matched mask is unreadable or the dimensions differ, the app reports the issue and still exports that image’s binary road mask.

### Compare before and after photos

Choose **Before / after**, upload two aligned 512 × 512 RGB photos with the same crop, scale, and orientation, and click **Compare road masks**. Red marks roads detected before and missing after. Cyan marks newly detected roads. **Potentially affected roads** measures the missing detections as a share of the before mask. **Download road-loss mask** saves the missing pixels as a binary PNG.

### Preview possible connections

Enable **Preview gap repair** after extracting roads. Short, well-supported links between predicted road ends appear in orange on a separate overlay. Flood pixels and their immediate vicinity block proposed links when a valid mask is available. The preview provides an additions-only mask for inspection. Routing and the standard exports use the original prediction.

## Approach and tech stack

| Stage | Implementation |
| --- | --- |
| Data preparation | [Dataset pipeline](agamotto/data/) validates image–mask pairs, groups identical and likely neighboring tiles before splitting, and applies matching rotations and flips during training. |
| Road segmentation | [PyTorch and torchvision](agamotto/model.py) implement U-Net variants with ImageNet-pretrained ResNet-18 and MobileNetV3-Large encoders. Training uses binary cross-entropy plus soft Dice loss. |
| Full-image inference | [Tiled inference](agamotto/tiling.py) runs the model on 512 × 512 windows, averages probabilities where windows overlap, and applies the selected threshold once to the stitched image. Inputs shorter than a window are padded and cropped back. |
| Flood analysis and routing | [Flood processing](agamotto/flood.py) combines the road and water masks with NumPy. [Routing](agamotto/routing.py) removes flooded pixels, thins the remaining mask with scikit-image, and uses A* to find the shortest connected path. SciPy supports the optional gap repair. |
| Interface and exports | [Streamlit](app.py) handles uploads, previews, and downloads. Pillow reads source images and writes PNGs. The standard upload workflow supports up to 4,096 pixels per side, 8,388,608 pixels per image, and 32 MB per file. |

## Evaluation

The supplied dataset contains 850 labeled 512 × 512 RGB tiles. The seeded group split uses **680 training, 85 validation, and 85 holdout tiles**. Groups are inferred from duplicate images and matching edges because the tiles lack geographic metadata.

Both U-Net variants were ranked by mean road intersection-over-union (IoU) over the validation tiles. The table shows each architecture’s best checkpoint and threshold after sweeping probabilities from 0.05 to 0.95.

| U-Net encoder | Training run duration | Selected threshold | Validation road IoU | Validation road F1 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 19m 25s | 0.60 | 46.53% | 61.98% |
| **MobileNetV3-Large** | **16m 44s** | **0.25** | **48.97%** | **64.23%** |

Run durations include validation and checkpoint writes on an RTX 3050 Laptop GPU.

The selected MobileNetV3-Large checkpoint at epoch 8 scored **50.64% mean road IoU** and **66.03% mean road F1** on the 85 held-out tiles using CPU inference at the frozen threshold of 0.25. Each tile has equal weight. A new training run may select a different checkpoint and threshold.

In a separate validation check, gap repair proposed 71 links across 39 tiles. The road labels confirmed 36 restored routes, 35 links remained unverified, and zero were classified as false connections. The validation dataset contains road labels. The water veto was checked with controlled masks.

The selected model took **239.0 ms median**, **397.7 ms at the 95th percentile**, and **429.5 ms for the slowest prediction** across all 85 validation tiles on an Intel Core i7-13620H with four PyTorch CPU threads. The benchmark uses single 512 × 512 tiles after five warm-up calls. All measured predictions finished under one second.

### Interpreting the results

Routing depends on continuity in the predicted road mask. A missed segment can disconnect a route, and an extra prediction can introduce a connection. An absent mask is treated as dry for the folder workflow, so the flood result depends on the mask coverage you supply. Before-and-after differences can also reflect alignment, lighting, or image quality. Review the source imagery and overlays alongside the results.

## Reproduce training and evaluation

Keep the supplied `ML-M1_road_tiles` folder in the repository root. The preparation command accepts the original nested archive layout or a directory containing `images/` and `masks/`. The first training run downloads the ImageNet encoder weights.

```powershell
.\.venv\Scripts\python.exe -m agamotto.data
.\.venv\Scripts\python.exe -m agamotto.train --architecture unet_resnet18 --device auto --epochs 10 --batch-size 4 --output artifacts/resnet18-baseline
.\.venv\Scripts\python.exe -m agamotto.train --architecture unet_mobilenet_v3_large --device auto --epochs 8 --batch-size 4 --output artifacts/mobilenet-baseline
.\.venv\Scripts\python.exe -m agamotto.select_model artifacts/resnet18-baseline artifacts/mobilenet-baseline --device auto --top-k 0 --output artifacts/road-model-selection.json
```

The data command writes `artifacts/data/split.json`. Training writes epoch checkpoints, metrics, and run settings. The selector checks every saved epoch with `--top-k 0` and writes the selected architecture, checkpoint, and threshold to the app’s default report path. Use fresh output paths on repeat runs. Set `--workers 0` for single-process data loading. For GPU training, install compatible CUDA builds of the pinned PyTorch packages.

With the same dataset manifest and checkpoint available, use the following commands to run evaluation and tests.

```powershell
.\.venv\Scripts\python.exe -m agamotto.evaluate_holdout --source-revision (git rev-parse HEAD) --output artifacts/holdout-run
.\.venv\Scripts\python.exe -m agamotto.evaluate_repair --output artifacts/repair-run
.\.venv\Scripts\python.exe -m agamotto.benchmark --device cpu --threads 4 --output artifacts/road-benchmark-cpu.json
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The holdout evaluator writes aggregate and per-tile scores and an example error-map sheet. The repair evaluator reports proposed-link outcomes against the validation labels. The benchmark reports model load, image decoding, and warmed single-tile inference separately, including whether every measured prediction was under one second. Uploads, overlays, and ZIP creation are outside that timing.
