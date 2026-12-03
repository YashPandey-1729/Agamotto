"""Compare conservative gap repair against the frozen model on validation tiles."""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from skimage.draw import line

from .data import RoadTileDataset
from .data.catalog import read_pair
from .data.splits import write_manifest
from .evaluate_holdout import file_hash, score_tile
from .inference import load_predictor
from .repair import Bridge, repair_gaps

CORRIDOR_RADIUS = 2
PIXEL_TOLERANCE = 1
MIN_BRIDGE_SUPPORT = 0.75
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)
RESTORED = "restored"
FALSE_CONNECTION = "false_connection"
UNVERIFIED = "unverified"


def _anchor_labels(
    truth_labels: np.ndarray,
    original_labels: np.ndarray,
    endpoint: tuple[int, int],
    component: int,
) -> set[int]:
    """Find labeled roads overlapping the endpoint's own component within two pixels."""
    row, col = endpoint
    radius = CORRIDOR_RADIUS
    window = (
        slice(max(0, row - radius), row + radius + 1),
        slice(max(0, col - radius), col + radius + 1),
    )
    labels = truth_labels[window][original_labels[window] == component]
    return set(np.unique(labels).tolist()) - {0}


def score_connections(
    original: np.ndarray, added: np.ndarray, truth: np.ndarray, bridges: tuple[Bridge, ...],
) -> list[dict]:
    """Check whether each new predicted route follows one nearby labeled route."""
    if not bridges:
        return []
    before, _ = ndimage.label(original, structure=EIGHT_CONNECTED)
    after, _ = ndimage.label(original | added, structure=EIGHT_CONNECTED)
    scores = []
    for bridge in bridges:
        start = tuple(int(value) for value in bridge.start)
        end = tuple(int(value) for value in bridge.end)
        pixels = np.asarray(bridge.pixels, dtype=np.intp)
        start_component, end_component = before[start], before[end]
        joined = bool(
            start_component and end_component and start_component != end_component
            and after[start] == after[end]
        )

        # Crop tightly so a distant connection through the same network cannot
        # count as evidence for this specific bridge.
        route_rows, route_cols = line(*start, *end)
        radius = CORRIDOR_RADIUS
        row_offset = max(0, int(route_rows.min()) - radius)
        col_offset = max(0, int(route_cols.min()) - radius)
        crop = (
            slice(row_offset, int(route_rows.max()) + radius + 1),
            slice(col_offset, int(route_cols.max()) + radius + 1),
        )
        route = np.zeros(truth[crop].shape, dtype=bool)
        route[route_rows - row_offset, route_cols - col_offset] = True
        corridor = ndimage.binary_dilation(route, structure=EIGHT_CONNECTED, iterations=radius)
        local_truth = truth[crop]
        truth_labels, _ = ndimage.label(local_truth & corridor, structure=EIGHT_CONNECTED)
        nearby_truth = ndimage.binary_dilation(
            local_truth, structure=EIGHT_CONNECTED, iterations=PIXEL_TOLERANCE,
        )
        support = float(nearby_truth[pixels[:, 0] - row_offset, pixels[:, 1] - col_offset].mean())
        anchor_start, anchor_end = (
            _anchor_labels(
                truth_labels, before[crop], (row - row_offset, col - col_offset), component,
            )
            for (row, col), component in ((start, start_component), (end, end_component))
        )

        status, reason = UNVERIFIED, "endpoint_label_support_missing_or_ambiguous"
        if not joined:
            reason = "no_new_predicted_route"
        elif len(anchor_start) == len(anchor_end) == 1:
            if anchor_start != anchor_end:
                status, reason = FALSE_CONNECTION, "ground_truth_has_no_route_in_corridor"
            elif support < MIN_BRIDGE_SUPPORT:
                reason = "insufficient_labeled_bridge_pixel_support"
            else:
                status, reason = RESTORED, "local_ground_truth_route_confirmed"

        scores.append({
            "start": list(start), "end": list(end), "added_pixels": pixels.tolist(),
            "joins_distinct_predicted_components": joined,
            "labeled_pixel_support": support, "status": status, "reason": reason,
        })
    return scores


def _mean_scores(rows: list[dict], version: str) -> dict:
    return {
        "mean_road_iou": math.fsum(row[version]["road_iou"] for row in rows) / len(rows),
        "mean_road_f1": math.fsum(row[version]["road_f1"] for row in rows) / len(rows),
    }


def evaluate(args: argparse.Namespace) -> dict:
    if args.output.exists():
        raise ValueError(f"Choose a fresh output folder; {args.output} already exists")
    manifest_hash = file_hash(args.manifest)
    selection_hash = file_hash(args.selection)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection.get("manifest_sha256") != manifest_hash:
        raise ValueError("The validation manifest does not match the frozen selection report")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    predictor = load_predictor(args.selection, device="cpu")
    checkpoint_hash = file_hash(predictor.checkpoint_path)
    dataset = RoadTileDataset(args.data_root, args.manifest, "validation", augment=False)
    started = time.perf_counter()
    rows = []
    connections: Counter[str] = Counter()
    examples = {}
    for pair in dataset.pairs:
        image, truth = read_pair(dataset.root, pair)
        probabilities = predictor.predict_probabilities(image)
        original = probabilities >= predictor.threshold
        result = repair_gaps(original, probabilities, threshold=predictor.threshold)
        scores = score_connections(original, result.added, truth, result.bridges)
        for score in scores:
            status = score["status"]
            connections[status] += 1
            examples.setdefault(status, {"tile_id": pair.tile_id, **score})
        rows.append({
            "tile_id": pair.tile_id,
            "original": score_tile(pair.tile_id, original, truth),
            "repaired": score_tile(pair.tile_id, original | result.added, truth),
            "connections": scores,
        })

    accepted = sum(connections.values())
    original_scores = _mean_scores(rows, "original")
    repaired_scores = _mean_scores(rows, "repaired")
    report = {
        "format_version": 1, "split": "validation", "tiles": len(rows),
        "source_revision": args.source_revision,
        "manifest_sha256": manifest_hash, "selection_sha256": selection_hash,
        "checkpoint_sha256": checkpoint_hash, "architecture": predictor.architecture,
        "epoch": predictor.epoch, "threshold": predictor.threshold, "device": str(predictor.device),
        "checkpoint": str(predictor.checkpoint_path), "torch_version": str(torch.__version__),
        "seconds": time.perf_counter() - started,
        "original": original_scores, "repaired": repaired_scores,
        "delta": {key: repaired_scores[key] - value for key, value in original_scores.items()},
        "connection_metric": {
            "connectivity": 8, "corridor_radius_pixels": CORRIDOR_RADIUS,
            "endpoint_neighborhood_radius_pixels": CORRIDOR_RADIUS,
            "bridge_pixel_tolerance": PIXEL_TOLERANCE, "minimum_bridge_support": MIN_BRIDGE_SUPPORT,
            "restored": "A new predicted connection with a nearby labeled route and enough bridge pixel support.",
            "false_connection": "Both endpoints uniquely overlap labeled roads, with no labeled route nearby.",
            "unverified": "The local labels or topology do not establish either outcome.",
        },
        "water_masks_available": False,
        "connections": {
            "accepted_bridges": accepted,
            "tiles_with_bridges": sum(bool(row["connections"]) for row in rows),
            "restored_routes": connections[RESTORED],
            "false_connections": connections[FALSE_CONNECTION],
            "unverified_connections": connections[UNVERIFIED],
            "false_connection_rate": connections[FALSE_CONNECTION] / accepted if accepted else None,
        },
        "examples": examples,
        "per_tile": rows,
    }
    if (
        file_hash(args.manifest) != manifest_hash or file_hash(args.selection) != selection_hash
        or file_hash(predictor.checkpoint_path) != checkpoint_hash
    ):
        raise RuntimeError("The manifest, selection report, or checkpoint changed during evaluation")
    args.output.mkdir(parents=True)
    write_manifest(args.output / "metrics.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=Path("artifacts/road-model-selection.json"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data/split.json"))
    parser.add_argument("--data-root", type=Path, default=Path("ML-M1_road_tiles"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/gap-repair-validation"))
    parser.add_argument("--source-revision", help="Optional Git revision recorded with the results")
    args = parser.parse_args()
    try:
        report = evaluate(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    for key in ("original", "repaired"):
        scores = report[key]
        print(f"{key.capitalize():8} | road IoU {scores['mean_road_iou']:.4%} | road F1 {scores['mean_road_f1']:.4%}")
    counts = report["connections"]
    print(f"{report['tiles']} validation tiles | {counts['accepted_bridges']} accepted bridges | "
          f"{counts['restored_routes']} restored | {counts['false_connections']} false | "
          f"{counts['unverified_connections']} unverified")
    print(f"Saved {args.output / 'metrics.json'}")


if __name__ == "__main__":
    main()
