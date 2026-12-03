"""Generate a local split manifest from a folder of labeled tiles."""

import argparse
from pathlib import Path

from .splits import DEFAULT_RATIOS, DEFAULT_SEED, build_manifest, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("ML-M1_road_tiles"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/data/split.json"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--ratios", type=float, nargs=3, default=DEFAULT_RATIOS,
        metavar=("TRAIN", "VALIDATION", "HOLDOUT"),
        help="split ratios that sum to 1 (default: 0.8 0.1 0.1)",
    )
    args = parser.parse_args()

    try:
        manifest = build_manifest(args.data_root, seed=args.seed, ratios=tuple(args.ratios))
        write_manifest(args.output, manifest)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    grouping = manifest["grouping"]
    print(f"Matched {len(grouping['matched_seams'])} seams across {grouping['groups']} inferred groups.")
    for split, stats in manifest["summary"].items():
        print(f"{split:>10}: {stats['tiles']:>4} tiles, {stats['road_fraction']:.2%} road pixels")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
