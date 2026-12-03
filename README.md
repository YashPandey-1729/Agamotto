# Agamotto

Agamotto extracts roads from aerial images. The Streamlit app uses the model and probability threshold chosen on the validation split to generate downloadable road masks.

## Prepare the data

Use Python 3.10 or newer. Keep the supplied `ML-M1_road_tiles` directory in your local checkout. The data command accepts the archive's nested layout or a directory with `images/` and `masks/` directly inside it.

```shell
python -m pip install -r requirements.txt
python -m agamotto.data
```

The command checks file pairing, encoding, and dimensions. It records relative paths, road coverage, group membership, and the split in `artifacts/data/split.json`. Use `--data-root` and `--output` to change paths, or `--seed` and `--ratios` to configure the split. The default target is 80% train, 10% validation, and 10% holdout with seed 42. Group sizes can affect the final counts.

The grouping step keeps identical decoded images together and matches likely neighbors using reciprocal RGB edge matches. It links connected tiles into a single group before splitting. The inferred groups help reduce leakage from shared seams. Geographic coverage remains unverified because the supplied tiles lack location metadata. Keep the supplied dataset and generated manifest local.

## Load samples for training

```python
from agamotto.data import RoadTileDataset

dataset = RoadTileDataset("ML-M1_road_tiles", "artifacts/data/split.json", "train")
sample = dataset[0]
```

Each sample has a `tile_id`, an ImageNet-normalized `float32` RGB array with shape `(3, 512, 512)`, and a binary `float32` road mask with shape `(1, 512, 512)`. Training samples get paired quarter-turn rotations and horizontal flips by default. Validation and holdout samples use their original orientation. When PyTorch is installed, pass `dataset` to `torch.utils.data.DataLoader` for batching. Future inference code can reuse `agamotto.data.normalize_rgb` to apply the same normalization.

```shell
python -m unittest discover -s tests
```

## Phase 2: verify the model pipeline

The model is a U-Net with a pretrained ImageNet ResNet-18 encoder, four encoder skip connections, and a full-resolution decoder. It returns one road logit per input pixel. The loss adds `BCEWithLogitsLoss` and mean per-tile soft Dice loss with equal weights. Mask probabilities are thresholded at 0.5 for road IoU and F1; scores are averaged over tiles, excluding the background class. Empty ground truth plus an empty prediction scores 1.

Create a training environment (PowerShell example):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
```

For an NVIDIA GPU, install the matching CUDA wheels before running training. The verified local environment uses PyTorch 2.9.1 and torchvision 0.24.1 with CUDA 12.8:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Prepare the Phase 1 manifest if it does not already exist, then run the learning check:

```powershell
.\.venv\Scripts\python.exe -m agamotto.data
.\.venv\Scripts\python.exe -m agamotto.overfit --device auto
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The first model construction downloads the published ResNet-18 encoder weights (about 45 MB). The check selects eight tiles **only from the manifest's training split**, using seed 42. It caches them without augmentation and trains every layer at the original 512 × 512 resolution, with batch size 2, AdamW at learning rate 0.001, and CUDA mixed precision when available. It checks inference-mode predictions after every epoch, stops at mean training road IoU >= 0.85, and allows up to 120 epochs by default. It exits unsuccessfully if that target is missed or the loss does not improve.

Use `--tiles 16`, `--epochs`, `--batch-size`, `--lr`, `--seed`, `--data-root`, and `--manifest` to configure a run. Use a fresh `--output` directory to repeat the check; existing results are protected from overwriting. On CPU the same command works but takes longer. CUDA kernels can still differ slightly between hardware/software versions despite fixed seeds and deterministic cuDNN settings.

Local outputs in `artifacts/phase2/`:

| File or directory | Contents |
|---|---|
| `config.json` | Tile IDs, seed, manifest hash, normalization, versions, and training settings |
| `history.json` | Initial and per-epoch loss, mean road IoU/F1, and per-tile metrics |
| `best.pt` | Best training-IoU model weights, configuration, epoch, and metrics |
| `summary.json` | Pass/fail result, initial/best metrics, and elapsed time |
| `before/`, `after/` | Binary 512 × 512 predictions and comparison sheets for every selected tile |

Each comparison sheet shows the image, ground truth, predicted mask, cyan prediction overlay, and errors (green = true positive, red = false positive, yellow = missed road). Inspect the sheets for image-mask alignment, learned road shapes, and an absence of all-background collapse. These are **training-set memorization scores**, not validation or holdout performance. Full baseline training and validation-based checkpoint/threshold selection belong to later phases.

Load a saved model without downloading encoder weights:

```python
import torch
from agamotto.model import RoadUNet

checkpoint = torch.load("artifacts/phase2/best.pt", map_location="cpu", weights_only=True)
model = RoadUNet(pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

For inference, reuse Phase 1's `normalize_rgb`, add a batch dimension, and apply `torch.sigmoid` to the output logits. The Phase 2 checkpoint is a diagnostic model fitted to eight tiles. Keep the supplied images, masks, manifest, checkpoints, and previews local; generated artifacts remain ignored by Git.

### Verified Phase 2 run (2026-12-03)

Built from Phase 1 commit `fd30a1a`. The supplied 850 pairs produced 680 training, 85 validation, and 85 holdout tiles. The default eight-tile check passed on an RTX 4060 Laptop GPU at epoch 102 (about 32 seconds for the run after dependency/data setup).

| Metric on the eight fixed training tiles | Before training | Best checkpoint |
|---|---:|---:|
| BCE + Dice loss | 1.4816 | 0.2759 |
| Mean road IoU | 0.00% | 85.49% |
| Mean road F1 | 0.00% | 92.10% |

All eight comparison sheets were visually inspected. Predictions follow the road networks and align with the labels; remaining errors include small gaps, thin branches, and road-width differences. Per-tile IoU ranges from 75.31% to 90.95%. The saved checkpoint also reloads on CPU with downloads blocked and reproduces the aggregate scores to within 0.00001. All eight saved prediction PNGs are 512 × 512 grayscale images containing only 0 and 255. Nine data/model tests pass in the CUDA training environment. No validation or holdout metrics were used for this memorization check. Full records and imagery remain in the ignored local `artifacts/phase2/` directory.

## Phase 3 baseline training

With the training environment and Phase 1 manifest ready, run:

```powershell
.\.venv\Scripts\python.exe -m agamotto.train --device auto
```

The trainer fine-tunes the ImageNet-initialized U-Net using the full training split at 512 × 512, with paired rotation and flip augmentation. It runs validation after each epoch and reports tile-averaged road IoU and F1 at a fixed probability threshold of 0.5. The holdout remains reserved for final evaluation.

The defaults are ten epochs, batch size two, two data-loader workers, seed 42, and AdamW at learning rate 0.0003. CUDA runs use mixed precision. Use `--workers 0` for single-process data loading and a fresh `--output` directory for each run.

| Local artifact under `artifacts/phase3/` | Contents |
|---|---|
| `config.json` | Run settings, versions, normalization, and manifest hash |
| `checkpoints/epoch_*.pt` | Model weights and validation metrics for each epoch |
| `best.pt` | Checkpoint with the highest validation road IoU at 0.5 |
| `history.json`, `summary.json` | Per-epoch losses and scores, best epoch, and elapsed time |

### Verified Phase 3 run (2026-12-03)

The RTX 3050 laptop run trained for 10 epochs on 680 tiles and scored all 85 validation tiles after each epoch. It used batch size four, two workers, and CUDA mixed precision. Training and validation took about 19 minutes.

| Checkpoint | Validation loss | Mean road IoU | Mean road F1 |
|---|---:|---:|---:|
| Epoch 1 | 1.2466 | 32.56% | 48.03% |
| Epoch 8 (highest IoU at 0.5) | 0.7033 | 46.34% | 61.84% |
| Epoch 10 | 0.6163 | 43.60% | 58.67% |

## Model selection within the original training budget

The `unet_mobilenet_v3_large` candidate uses an ImageNet-pretrained MobileNetV3-Large encoder, four U-Net skip connections, and a compact decoder. It predicts one road logit per pixel at 512 × 512. Training uses the same data split, augmentation, loss, and learning rate as the ResNet-18 run.

```powershell
.\.venv\Scripts\python.exe -m agamotto.train --architecture unet_mobilenet_v3_large --device cuda --epochs 14 --batch-size 4 --workers 2 --max-training-seconds 1080 --output artifacts/mobilenet-baseline
.\.venv\Scripts\python.exe -m agamotto.select_model artifacts/phase3 artifacts/mobilenet-baseline --device cuda --top-k 0 --max-training-seconds 1164.525 --output artifacts/road-model-selection.json
```

The training budget includes validation and checkpoint writes. The trainer uses completed epoch times to decide whether to start another epoch, and the selector checks the measured duration before considering a run. Selection compares both architectures at a fixed probability of 0.50 and sweeps thresholds from 0.05 to 0.95 on the same validation tiles. The holdout remains available for final evaluation.

The local `artifacts/road-model-selection.json` report identifies the selected checkpoint, architecture, probability threshold, and validation results. Use `build_model(architecture, pretrained=False)` to reload the selected weights offline.

### Validation comparison

Both runs used 680 training tiles and the same 85 validation tiles on the RTX 3050. The compact run completed eight epochs within the time budget. The selector scored all 18 saved checkpoints and ranked them by mean road IoU.

| U-Net encoder | Training and validation time | Best road IoU at 0.50 | Best calibrated road IoU | Road F1 at that threshold | Selected threshold |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 19m 25s | 46.34% | 46.53% | 61.98% | 0.60 |
| MobileNetV3-Large | 16m 44s | 48.74% | 48.97% | 64.23% | 0.25 |

The selected checkpoint is `artifacts/mobilenet-baseline/checkpoints/epoch_008.pt` at threshold 0.25. It reloaded offline and produced a grayscale 512 × 512 PNG with binary pixel values. The run's `best.pt` tracks the fixed 0.50 threshold, so use the selection report to load the calibrated winner.

## Phase 4 Streamlit road extraction

Install the app dependencies and start Streamlit from the project root. Open `http://127.0.0.1:8501`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Upload one or more RGB JPG or PNG images and click **Extract roads**. Use **Image to inspect** to switch between results. Each result shows the original, predicted mask, cyan road overlay and percentage of pixels predicted as road. Download an individual mask or a ZIP for a batch. An image named `tile_0001.jpg` produces `tile_0001.png`, a grayscale PNG at the original dimensions with `0` for background and `255` for roads. Give each input a distinct filename stem.

The model reads 512 × 512 tiles. Larger images use at least 64 pixels of overlap between neighboring tiles, with the final tile aligned to the image edge. The app averages road probabilities in overlapping regions and applies the selected threshold once to the stitched image. It pads any side shorter than 512 for inference and crops the prediction to the original dimensions. Uploads support up to 4,096 pixels per side, 8,388,608 pixels in total, and 32 MB per file. A supplied flood mask must match the image dimensions. The route planner uses the full stitched mask and can route across tile boundaries where the predicted road is connected.

The app loads `artifacts/road-model-selection.json` and its winning checkpoint once per model configuration. It uses the selected probability threshold for every tile. The built-in sample previews a synthetic reference mask. A local copy of the report and trained weights is enough to run the app offline after dependencies are installed. Use the `AGAMOTTO_SELECTION` environment variable to point at a different report or set `AGAMOTTO_DEVICE` to `cpu` to run without CUDA. If the report or checkpoint changes at the same path, restart Streamlit.

If the Phase 3 run directories are available, use the selection command above to generate the report. If the trained weights are missing, reproduce the selected MobileNetV3-Large architecture and select a checkpoint and threshold by mean road IoU on the validation split:

```powershell
.\.venv\Scripts\python.exe -m agamotto.train --architecture unet_mobilenet_v3_large --device auto --epochs 8 --batch-size 4 --workers 4 --output artifacts/mobilenet-baseline
.\.venv\Scripts\python.exe -m agamotto.select_model artifacts/mobilenet-baseline --device auto --top-k 0 --output artifacts/road-model-selection.json
```

Use fresh output paths when repeating a run. The selector records paths relative to the report when the checkpoint is inside the report's directory tree, so moving both together preserves the link.

The Phase 4 local run reproduced MobileNetV3-Large on the existing split because the original Phase 3 weights were unavailable in this checkout. The selector compared eight checkpoints at thresholds from 0.05 to 0.95 on the 85 validation tiles. It selected epoch 8 at threshold **0.45**, with **48.99% mean road IoU** and **64.23% mean road F1**. Use this run's selection report with its own weights. The run used 680 training tiles and took about 4 minutes 18 seconds including validation and checkpoint writes on an RTX 4060 Laptop GPU.

## Phase 5 holdout evaluation and rehearsal

Phase 5 used the local Phase 3 MobileNetV3-Large checkpoint from epoch 8 with its frozen threshold of **0.25**. The Phase 4 run described above has its own checkpoint and threshold. The evaluator uses the same CPU inference path as the offline app and checks that the split manifest matches the selection report.

| Local holdout tiles | Mean road IoU | Mean road F1 |
|---:|---:|---:|
| 85 | **50.64%** | **66.03%** |

Scores give each tile equal weight. The visual review found missed faint roads and extra predictions relative to the labels in a dense urban tile. The offline browser rehearsal verified single JPG and batch JPG/PNG uploads, coverage and overlays, same-stem PNG downloads, and ZIP export. Every downloaded mask was 512 × 512 grayscale with values `0` and `255` and matched direct CPU inference pixel for pixel. The batch also handled an invalid-size tile alongside valid inputs. All 23 automated tests passed.

With the local dataset, manifest, selection report, and frozen checkpoint in place, run the evaluator from the project root in PowerShell. Use a fresh output path for repeat runs.

```powershell
.\.venv\Scripts\python.exe -m agamotto.evaluate_holdout --source-revision (git rev-parse HEAD) --output artifacts/phase5/holdout-run
```

The evaluator writes per-tile and aggregate scores to `metrics.json` and an error-map sheet to `examples.png`. It records hashes for the local split manifest, selection report, and checkpoint. Keep these generated artifacts with the local dataset and model weights.

## Rising Water twist

In Streamlit, upload the image under **Aerial images** and a PNG mask of the same dimensions under **Flood masks (optional)**. White pixels mark water. In a batch, use matching stems such as `sample_1.jpg` and `sample_1_flood.png`, or `sample_1.jpg` and `sample_1.png`. A single image and a single mask are paired automatically.

Click **Extract roads** and select a tile. The flood mask appears beside the predicted road mask, with water shown in white. The overlay marks predicted usable roads in green and predicted submerged roads in red. **Usable roads** divides the number of predicted road pixels outside the flood mask by the total number of predicted road pixels. It shows `N/A` when the model predicts no roads. The normal road mask download still includes all predicted roads. You can change the flood mask to compare water levels without running road extraction again.

### Process two folders in one batch

Choose **Upload folders** in Streamlit. Select your `flood/` folder under **Aerial image folder** and your `mask/` folder under **Flood mask folder (optional)**. The folder names can vary. Name each PNG mask with the image stem followed by `_flood.png` and keep it in the same relative subfolder. For example, `mask/east/test_001_flood.png` matches `flood/east/test_001.jpg`. This convention also works for `.jpeg` and `.png` aerial images. The app also accepts an exact filename match as a fallback. An image without a matching mask is treated as dry. Matched masks must have the same dimensions as the image.

Click **Process all images**, then **Download all output images**. The ZIP preserves subfolders under `overlays/` and `road_masks/`. Overlays show submerged roads in red and usable roads in green when a mask is present, and predicted roads in cyan for dry images. A matched mask that cannot be read or has the wrong dimensions produces an error for that image. Its binary road mask is still included in the ZIP.

## Road routing

Install the packages in `requirements-demo.txt` and restart Streamlit if needed. Enable **Plan a route** under the result, then click near a road to set the start and destination. The planner uses the shortest path along predicted road centerlines and marks the points it snapped to. Route length is measured in pixels.

Adding or replacing a flood mask recalculates the route with the same selected endpoints and flooded pixels excluded. If a point is flooded or the dry roads no longer connect, the planner explains why it could not find a route. **Clear route points** starts over. You can try routing without model weights using **Built-in sample**.

## Laptop inference benchmark

Run the benchmark from the project root with the trained checkpoint, its selection report, and the matching dataset split available locally:

```powershell
.\.venv\Scripts\python.exe -m agamotto.benchmark --device cpu --output artifacts/road-benchmark-cpu.json
```

The default measures every validation tile once, after five warm-up calls. It reports model loading and image reading/decoding separately from warmed batch-size-one predictions. Prediction time includes normalization, model inference, thresholding, and returning the binary mask. The one-second target is met when every measured prediction finishes in under 1,000 ms. Streamlit upload, preview, and download times are outside this benchmark.

Set `--threads` to record a specific CPU thread count, or use `--limit` and `--seed` for a reproducible subset. Choose a fresh `--output` file for repeat runs. The JSON includes individual timings and identifies the model, device, threshold, and dataset split used.

## Conservative gap repair

Enable **Preview gap repair** after extracting roads. The app shows an additions-only mask and marks proposed links in orange on a separate overlay. The individual PNG and batch ZIP downloads contain the original predictions.

The repair traces the direction of the predicted road ends and considers straight links between disconnected components up to 12 pixels apart. Both ends must point towards the gap with at most 1.5 pixels of sideways offset. The probability checks scale with the checkpoint's road threshold. At the validation run's threshold of 0.25, each added pixel needs probability of at least 0.10 and the proposed segment needs a mean of at least 0.18. The repair skips ambiguous pairs, links that would touch an unrelated road component, and links that would create a cycle. A supplied matching flood mask blocks any segment that crosses water or comes within one pixel of it. If any flood masks are uploaded, an image needs a valid matching mask to preview repairs.

Run the comparison on the validation split with the same model selection report as the app:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m agamotto.evaluate_repair --output artifacts/gap-repair-validation
```

Use a fresh output folder for repeat runs. On 85 validation tiles with the frozen MobileNetV3-Large checkpoint at threshold 0.25, the repair proposed **71 links across 39 tiles**. Local labels confirmed **36 restored routes** and **0 false connections**, with **35 unverified**. A restored route needs a new predicted connection, a labeled route within a two-pixel corridor, and at least 75% of added pixels within one pixel of a road label. A false connection has endpoints anchored to different labeled roads with no labeled route through that corridor. The validation set contains road labels. The water veto was checked with controlled flood masks.

| Validation mask | Mean road IoU | Mean road F1 |
|---|---:|---:|
| Original | 48.9753% | 64.2359% |
| With proposed links | 48.9800% | 64.2418% |

The local report includes per-tile scores, route classifications, and example coordinates. IoU and F1 changed little because the proposed links add few pixels.

## Before and after a disaster

Select **Before / after** in Streamlit, upload two aligned 512 × 512 RGB PNG or JPG photos of the same area, and click **Compare road masks**. Use the same crop, scale, and orientation so corresponding pixels cover the same ground. The app runs the existing checkpoint and threshold on both photos.

The overlay marks roads detected before and missing after in red, and newly detected roads in cyan. **Potentially affected roads** is the number of missing road pixels divided by the number detected before. It shows `N/A` if no road was detected before. **Download road-loss mask** exports just the missing road pixels as a binary PNG.

The comparison estimates changes in road detections. Differences in alignment, shadows, and image quality can also change the masks. The two predicted masks are visible beside the overlay so users can inspect the evidence for each change.
