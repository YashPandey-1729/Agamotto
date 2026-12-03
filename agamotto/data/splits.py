"""Create and persist a reproducible, group-aware dataset split."""

import json
import math
import os
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import mkstemp

from .catalog import MASK_THRESHOLD, TILE_SIZE, discover_pairs, read_pair, resolve_data_root
from .grouping import EdgeSettings, fingerprint_image, infer_groups

SPLITS = ("train", "validation", "holdout")
DEFAULT_RATIOS = (0.8, 0.1, 0.1)
DEFAULT_SEED = 42
MANIFEST_VERSION = 1


def assign_splits(
    group_by_tile: dict[str, str], seed: int, ratios: tuple[float, float, float]
) -> dict[str, str]:
    if len(ratios) != len(SPLITS) or not all(0 < ratio < 1 for ratio in ratios):
        raise ValueError("Provide three positive split ratios")
    if not math.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must sum to 1")

    tiles_by_group = defaultdict(list)
    for tile_id, group_id in sorted(group_by_tile.items()):
        tiles_by_group[group_id].append(tile_id)
    groups = list(tiles_by_group.values())
    if len(groups) < len(SPLITS):
        raise ValueError("At least three independent groups are required for a three-way split")

    # Place large groups first. The seed determines the order of equally sized groups.
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    targets = {name: ratio * len(group_by_tile) for name, ratio in zip(SPLITS, ratios)}
    counts = dict.fromkeys(SPLITS, 0)
    assignments = {}
    for index, group in enumerate(groups):
        empty = [name for name in SPLITS if counts[name] == 0]
        candidates = empty if len(groups) - index == len(empty) else SPLITS
        split = min(candidates, key=lambda name: (counts[name] + len(group)) / targets[name])
        counts[split] += len(group)
        assignments.update(dict.fromkeys(group, split))
    return assignments


def build_manifest(
    data_root: str | Path,
    seed: int = DEFAULT_SEED,
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
) -> dict:
    root = resolve_data_root(data_root)
    pairs = discover_pairs(root)
    road_fractions = {}
    fingerprints = {}
    for pair in pairs:
        image, mask = read_pair(root, pair)
        road_fractions[pair.tile_id] = float(mask.mean())
        fingerprints[pair.tile_id] = fingerprint_image(image)

    settings = EdgeSettings()
    groups = infer_groups(fingerprints, settings)
    assignments = assign_splits(groups.by_tile, seed, ratios)
    summaries = {}
    for split in SPLITS:
        members = [tile_id for tile_id, value in assignments.items() if value == split]
        summaries[split] = {
            "tiles": len(members),
            "groups": len({groups.by_tile[tile_id] for tile_id in members}),
            "road_fraction": math.fsum(road_fractions[tile_id] for tile_id in members) / len(members),
        }

    return {
        "version": MANIFEST_VERSION,
        "seed": seed,
        "tile_size": TILE_SIZE,
        "mask_threshold": MASK_THRESHOLD,
        "target_ratios": dict(zip(SPLITS, ratios)),
        "grouping": {
            "method": "reciprocal_edge_matches_and_exact_image_duplicates",
            "edge_settings": asdict(settings),
            "groups": len(set(groups.by_tile.values())),
            "duplicate_tiles": groups.duplicate_tiles,
            "matched_seams": [asdict(seam) for seam in groups.seams],
        },
        "summary": summaries,
        "tiles": [
            {
                **asdict(pair),
                "group": groups.by_tile[pair.tile_id],
                "split": assignments[pair.tile_id],
                "road_fraction": road_fractions[pair.tile_id],
            }
            for pair in pairs
        ],
    }


def write_manifest(path: str | Path, manifest: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, filename = mkstemp(dir=target.parent, prefix=".split-", suffix=".tmp")
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
