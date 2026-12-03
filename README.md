# Agamotto

Agamotto extracts roads from 512 × 512 aerial image tiles. Phase 1 prepares the labeled tiles for training, validation, and local holdout evaluation.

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
