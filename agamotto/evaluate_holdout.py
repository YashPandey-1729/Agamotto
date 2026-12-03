"""Score the frozen Agamotto model on the local holdout and render examples."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .data import RoadTileDataset
from .data.catalog import read_pair
from .data.splits import write_manifest
from .inference import RoadPredictor, load_predictor


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_tile(tile_id: str, prediction: np.ndarray, truth: np.ndarray) -> dict:
    tp = int(np.count_nonzero(prediction & truth))
    fp = int(np.count_nonzero(prediction & ~truth))
    fn = int(np.count_nonzero(~prediction & truth))
    union = tp + fp + fn
    return {
        "tile_id": tile_id,
        "road_iou": tp / union if union else 1.0,
        "road_f1": 2 * tp / (union + tp) if union else 1.0,
        "missed_road_fraction": fn / (tp + fn) if tp + fn else 0.0,
        "false_positive_fraction": fp / (tp + fp) if tp + fp else 0.0,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "predicted_road_fraction": float(prediction.mean()),
        "labeled_road_fraction": float(truth.mean()),
    }


def choose_examples(rows: list[dict]) -> list[tuple[str, dict]]:
    criteria = (
        ("Lowest road IoU", "road_iou", min),
        ("High missed-road fraction", "missed_road_fraction", max),
        ("High false-positive fraction", "false_positive_fraction", max),
        ("Strongest overlap", "road_iou", max),
    )
    remaining = rows.copy()
    examples = []
    for label, metric, pick in criteria:
        if not remaining:
            break
        row = pick(remaining, key=lambda item: item[metric])
        remaining.remove(row)
        examples.append((label, row))
    return examples


def render_examples(
    examples: list[tuple[str, dict]], dataset: RoadTileDataset,
    predictor: RoadPredictor, path: Path,
) -> None:
    tile_size, gap, gutter = 256, 12, 20
    width = 4 * tile_size + 3 * gap + 2 * gutter
    row_height = tile_size + 45
    sheet = Image.new("RGB", (width, 115 + len(examples) * row_height), "#f5f8f7")
    draw = ImageDraw.Draw(sheet)
    try:
        large = ImageFont.load_default(size=26)
        regular = ImageFont.load_default(size=17)
    except TypeError:  # Pillow 10.0 has no size parameter.
        large = regular = ImageFont.load_default()
    ink = "#152d2d"
    draw.text((gutter, 14), "Agamotto holdout examples", font=large, fill=ink)
    draw.text((gutter, 52), "Error map   Green = overlap   Red = false positive   Yellow = missed road", font=regular, fill=ink)
    for column, heading in enumerate(("Aerial tile", "Ground truth", "Predicted road mask", "Error map")):
        draw.text((gutter + column * (tile_size + gap), 84), heading, font=regular, fill=ink)

    pairs = {pair.tile_id: pair for pair in dataset.pairs}
    for index, (label, row) in enumerate(examples):
        tile_id = row["tile_id"]
        image, truth = read_pair(dataset.root, pairs[tile_id])
        predicted = predictor.predict(image)
        errors = (image.astype(np.float32) * 0.46).astype(np.uint8)
        errors[truth & predicted] = (65, 220, 120)
        errors[predicted & ~truth] = (255, 82, 82)
        errors[truth & ~predicted] = (255, 224, 78)
        panels = (image, truth.astype(np.uint8) * 255, predicted.astype(np.uint8) * 255, errors)
        top = 106 + index * row_height
        detail = f"{label}  ·  {tile_id}  ·  IoU {row['road_iou']:.1%}  ·  F1 {row['road_f1']:.1%}"
        draw.text((gutter, top), detail, font=regular, fill=ink)
        for column, panel in enumerate(panels):
            interpolation = Image.Resampling.LANCZOS if column == 0 else Image.Resampling.NEAREST
            preview = Image.fromarray(panel).resize((tile_size, tile_size), interpolation)
            sheet.paste(preview, (gutter + column * (tile_size + gap), top + 27))
    sheet.save(path, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=Path("artifacts/road-model-selection.json"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data/split.json"))
    parser.add_argument("--data-root", type=Path, default=Path("ML-M1_road_tiles"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase5/holdout"))
    parser.add_argument("--source-revision", help="Optional Git revision recorded with the results")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a fresh output folder; {args.output} already exists")

    manifest_hash = file_hash(args.manifest)
    selection_hash = file_hash(args.selection)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection.get("manifest_sha256") != manifest_hash:
        parser.error("The holdout manifest does not match the frozen validation report")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    predictor = load_predictor(args.selection, device="cpu")
    checkpoint_hash = file_hash(predictor.checkpoint_path)
    dataset = RoadTileDataset(args.data_root, args.manifest, "holdout", augment=False)
    rows = []
    started = time.perf_counter()
    for pair in dataset.pairs:
        image, truth = read_pair(dataset.root, pair)
        prediction = predictor.predict(image)
        rows.append(score_tile(pair.tile_id, prediction, truth))

    examples = choose_examples(rows)
    metrics = {
        "format_version": 1,
        "source_revision": args.source_revision,
        "split": "holdout",
        "tiles": len(rows),
        "manifest_sha256": manifest_hash,
        "selection_sha256": selection_hash,
        "checkpoint_sha256": checkpoint_hash,
        "architecture": predictor.architecture,
        "epoch": predictor.epoch,
        "threshold": predictor.threshold,
        "checkpoint": str(predictor.checkpoint_path),
        "device": str(predictor.device),
        "torch_version": str(torch.__version__),
        "mean_road_iou": math.fsum(row["road_iou"] for row in rows) / len(rows),
        "mean_road_f1": math.fsum(row["road_f1"] for row in rows) / len(rows),
        "seconds": time.perf_counter() - started,
        "examples": [{"reason": label, **row} for label, row in examples],
        "per_tile": rows,
    }
    if (
        file_hash(args.manifest) != manifest_hash
        or file_hash(args.selection) != selection_hash
        or file_hash(predictor.checkpoint_path) != checkpoint_hash
    ):
        raise RuntimeError("The frozen manifest, selection, or checkpoint changed during evaluation")
    args.output.mkdir(parents=True)
    render_examples(examples, dataset, predictor, args.output / "examples.png")
    write_manifest(args.output / "metrics.json", metrics)
    print(f"{len(rows)} holdout tiles | road IoU {metrics['mean_road_iou']:.4%} | road F1 {metrics['mean_road_f1']:.4%}")
    print(f"Measured CPU scoring time {metrics['seconds']:.1f}s | outputs {args.output}")


if __name__ == "__main__":
    main()
