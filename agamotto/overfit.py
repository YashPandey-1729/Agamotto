"""Phase 2: learn 8-16 fixed training tiles and inspect saved road overlays."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from .data import RoadTileDataset
from .data.catalog import read_pair
from .data.dataset import IMAGENET_MEAN, IMAGENET_STD
from .losses import BCEDiceLoss
from .metrics import road_scores
from .model import RoadUNet


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def select_samples(dataset: RoadTileDataset, count: int, seed: int) -> list[dict]:
    """Cache the same unaugmented training tiles for every epoch."""
    if dataset.augment:
        raise ValueError("Disable augmentation for the fixed-tile learning check")
    if len(dataset) < count:
        raise ValueError(f"Requested {count} tiles, but train contains only {len(dataset)}")
    indices = sorted(random.Random(seed).sample(range(len(dataset)), count))
    samples = []
    for index in indices:
        sample = dataset[index]
        samples.append({
            "tile_id": sample["tile_id"],
            "image": torch.from_numpy(sample["image"]),
            "mask": torch.from_numpy(sample["mask"]),
        })
    if not any(sample["mask"].any().item() for sample in samples):
        raise ValueError("Selected tiles contain no road pixels; choose a different seed")
    return samples


@torch.inference_mode()
def evaluate(model, loader, criterion, device, threshold: float) -> dict:
    model.eval()
    loss_sum = 0.0
    rows = []
    for batch in loader:
        images, masks = batch["image"].to(device), batch["mask"].to(device)
        logits = model(images)
        loss_sum += criterion(logits, masks).item() * len(images)
        iou, f1 = road_scores(logits, masks, threshold)
        for tile_id, tile_iou, tile_f1 in zip(batch["tile_id"], iou.tolist(), f1.tolist()):
            rows.append({"tile_id": tile_id, "road_iou": tile_iou, "road_f1": tile_f1})
    return {
        "loss": loss_sum / len(rows),
        "road_iou": sum(row["road_iou"] for row in rows) / len(rows),
        "road_f1": sum(row["road_f1"] for row in rows) / len(rows),
        "per_tile": rows,
    }


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def save_previews(model, dataset, samples, device, threshold: float, output: Path) -> None:
    """Save all selected tiles at native resolution; keep source imagery local."""
    output.mkdir(parents=True, exist_ok=True)
    model.eval()
    pairs = {pair.tile_id: pair for pair in dataset.pairs}
    for sample in samples:
        tile_id = sample["tile_id"]
        image, truth = read_pair(dataset.root, pairs[tile_id])
        logits = model(sample["image"].unsqueeze(0).to(device))
        prediction = logits.sigmoid()[0, 0].cpu().numpy() >= threshold
        mask = Image.fromarray(prediction.astype(np.uint8) * 255)
        mask.save(output / f"{tile_id}_mask.png")
        overlay = image.copy()
        overlay[prediction] = (
            0.55 * image[prediction] + 0.45 * np.array([0, 255, 255])
        ).astype(np.uint8)
        errors = image.copy()
        errors[truth & prediction] = (0, 210, 0)
        errors[~truth & prediction] = (255, 50, 50)
        errors[truth & ~prediction] = (255, 220, 0)
        panels = [Image.fromarray(image), Image.fromarray(truth.astype(np.uint8) * 255),
                  mask, Image.fromarray(overlay), Image.fromarray(errors)]
        titles = [tile_id, "Ground truth", "Prediction (p >= 0.5)", "Prediction overlay",
                  "Green: TP | Red: FP | Yellow: FN"]
        titles[2] = f"Prediction (p >= {threshold:g})"
        sheet = Image.new("RGB", (512 * len(panels), 544), "white")
        draw = ImageDraw.Draw(sheet)
        for index, (panel, title) in enumerate(zip(panels, titles)):
            sheet.paste(panel, (index * 512, 32))
            draw.text((index * 512 + 8, 8), title, fill="black")
        sheet.save(output / f"{tile_id}_comparison.png")


def run(args: argparse.Namespace) -> dict:
    if (args.output / "summary.json").exists() or (args.output / "best.pt").exists():
        raise ValueError(f"Run already exists at {args.output}; choose a new --output directory")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this Python environment")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    # Avoid oversubscribing laptop CPUs; also makes CPU smoke tests practical.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything(args.seed)
    dataset = RoadTileDataset(args.data_root, args.manifest, "train", augment=False)
    samples = select_samples(dataset, args.tiles, args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(samples, batch_size=args.batch_size, shuffle=True,
                        generator=generator, num_workers=0)
    eval_loader = DataLoader(samples, batch_size=args.batch_size, num_workers=0)
    model = RoadUNet(pretrained=True).to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        "architecture": "unet_resnet18", "encoder_weights": "IMAGENET1K_V1",
        "loss": "BCEWithLogits + per-tile soft Dice (equal weights)",
        "seed": args.seed, "tiles": args.tiles, "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.lr,
        "threshold": args.threshold, "target_iou": args.target_iou,
        "augment": False, "tile_size": 512, "split": "train",
        "tile_ids": [sample["tile_id"] for sample in samples],
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "normalization": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()},
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
    }
    save_json(args.output / "config.json", config)
    started = time.perf_counter()
    initial = evaluate(model, eval_loader, criterion, device, args.threshold)
    history = [{"epoch": 0, **initial}]
    best_iou = -1.0
    print(f"Device: {device}; fixed train tiles: {', '.join(config['tile_ids'])}", flush=True)
    print(f"Initial loss={initial['loss']:.4f} IoU={initial['road_iou']:.4f}", flush=True)
    save_previews(model, dataset, samples, device, args.threshold, args.output / "before")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in loader:
            images, masks = batch["image"].to(device), batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, masks)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        # Evaluate in inference mode: this also checks BatchNorm running statistics.
        result = evaluate(model, eval_loader, criterion, device, args.threshold)
        history.append({"epoch": epoch, **result})
        save_json(args.output / "history.json", {"epochs": history})
        if result["road_iou"] > best_iou:
            best_iou = result["road_iou"]
            torch.save({"format_version": 1, "epoch": epoch, "config": config,
                        "metrics": result, "model_state_dict": model.state_dict()},
                       args.output / "best.pt")
        if epoch == 1 or epoch % 10 == 0 or result["road_iou"] >= args.target_iou:
            print(f"Epoch {epoch:3d}: loss={result['loss']:.4f} "
                  f"road IoU={result['road_iou']:.4f} F1={result['road_f1']:.4f}", flush=True)
        if result["road_iou"] >= args.target_iou:
            break
    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    best = evaluate(model, eval_loader, criterion, device, args.threshold)
    passed = best["road_iou"] >= args.target_iou and best["loss"] < initial["loss"]
    save_previews(model, dataset, samples, device, args.threshold, args.output / "after")
    summary = {"purpose": "Phase 2 training-set memorization check; not a generalization estimate",
               "passed": passed, "best_epoch": checkpoint["epoch"],
               "epochs_run": epoch, "initial": initial, "best": best,
               "seconds": time.perf_counter() - started,
               "checkpoint": "best.pt", "config": config}
    save_json(args.output / "summary.json", summary)
    print(f"{'PASS' if passed else 'FAIL'}: mean train road IoU={best['road_iou']:.4f}, "
          f"F1={best['road_f1']:.4f}; saved {args.output}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("ML-M1_road_tiles"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data/split.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase2"))
    parser.add_argument("--tiles", type=int, choices=range(8, 17), default=8)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--target-iou", type=float, default=0.85)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs, batch-size, and learning rate must be positive")
    if not 0 < args.threshold < 1 or not 0 < args.target_iou <= 1:
        parser.error("threshold must be in (0, 1), target-iou in (0, 1]")
    try:
        summary = run(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    if not summary["passed"]:
        parser.exit(1, "Learning check failed; inspect history and overlays before full training.\n")


if __name__ == "__main__":
    main()
