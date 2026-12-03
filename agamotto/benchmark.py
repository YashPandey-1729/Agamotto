"""Measure cold model load and warmed single-tile road inference on a laptop."""

import argparse
import hashlib
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .data import RoadTileDataset
from .data.splits import write_manifest
from .demo import decode_tile
from .inference import load_predictor


def latency_summary(milliseconds: list[float]) -> dict:
    return {
        "median": float(np.median(milliseconds)),
        "p95": float(np.percentile(milliseconds, 95)),
        "max": max(milliseconds),
    }


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(args.threads)

    started = time.perf_counter_ns()
    predictor = load_predictor(args.selection, device=args.device)
    if predictor.device.type == "cuda":
        torch.cuda.synchronize(predictor.device)
    cold_load_ms = (time.perf_counter_ns() - started) / 1_000_000

    selection_bytes = args.selection.read_bytes()
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    selected_manifest = json.loads(selection_bytes).get("manifest_sha256")
    if selected_manifest is not None and selected_manifest != manifest_hash:
        raise ValueError("The benchmark manifest does not match the frozen model selection.")

    dataset = RoadTileDataset(args.data_root, args.manifest, args.split, augment=False)
    pairs = sorted(dataset.pairs, key=lambda pair: pair.tile_id)
    count = min(args.limit, len(pairs)) if args.limit is not None else len(pairs)
    pairs = random.Random(args.seed).sample(pairs, count)

    decode_ms = []
    images = []
    for pair in pairs:
        started = time.perf_counter_ns()
        images.append(decode_tile((dataset.root / pair.image).read_bytes()))
        decode_ms.append((time.perf_counter_ns() - started) / 1_000_000)

    for i in range(args.warmup):
        predictor.predict(images[i % count])

    prediction_ms = []
    for image in images:
        started = time.perf_counter_ns()
        # The returned CPU NumPy mask also makes CUDA wait for completion.
        predictor.predict(image)
        prediction_ms.append((time.perf_counter_ns() - started) / 1_000_000)

    inference = latency_summary(prediction_ms)
    return {
        "format_version": 1,
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(predictor.device),
        "device_name": (
            torch.cuda.get_device_name(predictor.device)
            if predictor.device.type == "cuda" else platform.processor() or platform.machine()
        ),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "architecture": predictor.architecture,
        "checkpoint": str(predictor.checkpoint_path),
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "manifest_sha256": manifest_hash,
        "epoch": predictor.epoch,
        "threshold": predictor.threshold,
        "split": args.split,
        "seed": args.seed,
        "tiles": count,
        "warmup_calls": args.warmup,
        "cold_model_load_ms": cold_load_ms,
        "tile_read_and_decode_ms": latency_summary(decode_ms),
        "warm_inference_ms": inference,
        "target_ms_per_tile": 1000,
        "all_tiles_under_target": inference["max"] < 1000,
        "per_tile": [
            {"tile_id": pair.tile_id, "read_and_decode_ms": decode, "warm_inference_ms": prediction}
            for pair, decode, prediction in zip(pairs, decode_ms, prediction_ms)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=Path("artifacts/road-model-selection.json"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data/split.json"))
    parser.add_argument("--data-root", type=Path, default=Path("ML-M1_road_tiles"))
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--threads", type=int, default=min(4, torch.get_num_threads()))
    parser.add_argument("--split", choices=("validation", "train"), default="validation")
    parser.add_argument("--limit", type=int, help="number of tiles to sample (default: the whole split)")
    parser.add_argument("--warmup", type=int, default=5, help="prediction calls before timing (default: 5)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.threads < 1 or args.warmup < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--threads, --warmup, and --limit must be positive")
    if args.output is not None and args.output.exists():
        parser.error(f"Choose a fresh output file; {args.output} already exists")

    try:
        report = run(args)
        if args.output is not None:
            write_manifest(args.output, report)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    inference = report["warm_inference_ms"]
    print(f"{report['architecture']} | {report['device']} | {report['tiles']} {report['split']} tiles")
    print(f"Cold model load: {report['cold_model_load_ms']:.1f} ms")
    print(f"Warm inference: median {inference['median']:.1f} ms | "
          f"p95 {inference['p95']:.1f} ms | slowest {inference['max']:.1f} ms")
    print(f"All measured predictions under 1 second: {'yes' if report['all_tiles_under_target'] else 'no'}")
    if args.output is not None:
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
