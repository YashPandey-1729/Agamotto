"""Train the full-resolution road baseline and record validation scores."""

import argparse
import hashlib
import math
import shutil
import time
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader

from .data import RoadTileDataset
from .data.catalog import TILE_SIZE
from .data.dataset import IMAGENET_MEAN, IMAGENET_STD
from .data.splits import write_manifest
from .losses import BCEDiceLoss
from .metrics import road_scores
from .model import BASELINE_ARCHITECTURE, ENCODER_WEIGHTS, build_model
from .overfit import seed_everything


def make_loader(dataset, args: argparse.Namespace, *, shuffle: bool, amp: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=amp,
        generator=torch.Generator().manual_seed(args.seed if shuffle else args.seed + 1),
    )


def move_batch(batch, device: torch.device, amp: bool) -> tuple[torch.Tensor, torch.Tensor]:
    memory_format = torch.channels_last if amp else torch.contiguous_format
    return (
        batch["image"].to(device, non_blocking=amp, memory_format=memory_format),
        batch["mask"].to(device, non_blocking=amp),
    )


def train_epoch(
    model, loader, criterion, optimizer, scaler, device: torch.device,
    *, deadline: float | None = None,
) -> float | None:
    model.train()
    amp = device.type == "cuda"
    loss_sum = torch.zeros((), device=device)
    for batch in loader:
        if deadline is not None and time.perf_counter() >= deadline:
            return None
        images, masks = move_batch(batch, device, amp)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            loss = criterion(model(images), masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum.add_(loss.detach() * len(images))
    return loss_sum.item() / len(loader.dataset)


@torch.inference_mode()
def validate(model, loader, criterion, device: torch.device, threshold: float) -> dict:
    model.eval()
    amp = device.type == "cuda"
    totals = torch.zeros(3, device=device)
    for batch in loader:
        images, masks = move_batch(batch, device, amp)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            loss = criterion(logits, masks)
        iou, f1 = road_scores(logits, masks, threshold)
        totals.add_(torch.stack((loss * len(images), iou.sum(), f1.sum())))
    loss, iou, f1 = (totals / len(loader.dataset)).tolist()
    return {"loss": loss, "road_iou": iou, "road_f1": f1}


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def promote_checkpoint(source: Path, target: Path) -> None:
    temporary = target.with_suffix(".tmp")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> dict:
    if args.output.exists():
        raise ValueError(f"Output already exists at {args.output}; choose a new --output directory")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this Python environment")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    amp = device.type == "cuda"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything(args.seed)

    train_data = RoadTileDataset(args.data_root, args.manifest, "train")
    validation_data = RoadTileDataset(args.data_root, args.manifest, "validation")
    train_loader = make_loader(train_data, args, shuffle=True, amp=amp)
    validation_loader = make_loader(validation_data, args, shuffle=False, amp=amp)
    memory_format = torch.channels_last if amp else torch.contiguous_format
    architecture = getattr(args, "architecture", BASELINE_ARCHITECTURE)
    model = build_model(architecture, pretrained=True).to(device, memory_format=memory_format)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    config = {
        "architecture": architecture,
        "encoder_weights": ENCODER_WEIGHTS[architecture],
        "loss": "BCEWithLogits + per-tile soft Dice (equal weights)",
        "optimizer": "AdamW",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "learning_rate": args.lr,
        "seed": args.seed,
        "threshold": args.threshold,
        "tile_size": TILE_SIZE,
        "train_tiles": len(train_data),
        "validation_tiles": len(validation_data),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "normalization": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()},
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if amp else None,
        "cuda_amp": amp,
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
    }
    args.output.mkdir(parents=True)
    checkpoint_dir = args.output / "checkpoints"
    checkpoint_dir.mkdir()
    write_manifest(args.output / "config.json", config)
    print(
        f"{architecture} | {device} | {len(train_data)} train tiles | {len(validation_data)} validation tiles",
        flush=True,
    )

    history = []
    best = None
    started = time.perf_counter()
    time_budget = getattr(args, "max_training_seconds", None)
    deadline = started + time_budget if time_budget is not None else None
    longest_epoch = 0.0
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        if deadline is not None and epoch_started + longest_epoch >= deadline:
            break
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, deadline=deadline,
        )
        if train_loss is None or (deadline is not None and time.perf_counter() >= deadline):
            break
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
        metrics = validate(model, validation_loader, criterion, device, args.threshold)
        if not all(map(math.isfinite, metrics.values())):
            raise RuntimeError(f"Non-finite validation metrics at epoch {epoch}")

        checkpoint_path = checkpoint_dir / f"epoch_{epoch:03d}.pt"
        save_checkpoint(checkpoint_path, {
            "format_version": 1,
            "epoch": epoch,
            "config": config,
            "metrics": metrics,
            "model_state_dict": model.state_dict(),
        })
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation": metrics,
            "checkpoint": checkpoint_path.relative_to(args.output).as_posix(),
        }
        if best is None or metrics["road_iou"] > best["validation"]["road_iou"]:
            best = record
            promote_checkpoint(checkpoint_path, args.output / "best.pt")
        history.append(record)
        write_manifest(args.output / "history.json", {"epochs": history})
        longest_epoch = max(longest_epoch, time.perf_counter() - epoch_started)
        print(
            f"Epoch {epoch:02d}/{args.epochs}: train loss={train_loss:.4f} "
            f"validation loss={metrics['loss']:.4f} road IoU={metrics['road_iou']:.4f} "
            f"F1={metrics['road_f1']:.4f}",
            flush=True,
        )

    if best is None:
        raise RuntimeError("The time budget expired before a complete epoch was recorded")
    if len(history) < args.epochs:
        print(f"Stopped at {len(history)} complete epochs under the time-budget setting", flush=True)
    summary = {
        "epochs_run": len(history),
        "best": best,
        "checkpoint": "best.pt",
        "seconds": time.perf_counter() - started,
        "max_training_seconds": time_budget,
    }
    write_manifest(args.output / "summary.json", summary)
    print(f"Saved {args.output} | best epoch {best['epoch']}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("ML-M1_road_tiles"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data/split.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3"))
    parser.add_argument("--architecture", choices=ENCODER_WEIGHTS, default=BASELINE_ARCHITECTURE)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--max-training-seconds", type=float,
        help="Stop starting epochs when the remaining budget cannot fit the longest completed epoch",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch-size must be positive; workers must be nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 < args.threshold < 1:
        parser.error("learning rate must be positive and threshold must be in (0, 1)")
    if args.max_training_seconds is not None and (
        not math.isfinite(args.max_training_seconds) or args.max_training_seconds <= 0
    ):
        parser.error("maximum training seconds must be finite and positive")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
