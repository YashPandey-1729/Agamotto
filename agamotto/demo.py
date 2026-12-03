"""Image and reference-mask operations for the Streamlit preview."""

from io import BytesIO
from pathlib import PurePath

import numpy as np
from PIL import Image, ImageDraw

from .data.catalog import MASK_THRESHOLD, TILE_SIZE

MAX_IMAGE_SIDE = 4096
MAX_IMAGE_PIXELS = 8 * 1024 * 1024
MAX_UPLOAD_MB = 32


def _decode(
    content: bytes, formats: set[str], modes: set[str], description: str,
    *, convert_mode: str | None = None, expected_size: tuple[int, int] | None = (TILE_SIZE, TILE_SIZE),
) -> np.ndarray:
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format not in formats or image.mode not in modes:
                raise ValueError(f"Use a {description}.")
            if expected_size is not None and image.size != expected_size:
                width, height = expected_size
                raise ValueError(f"Expected {width} × {height} pixels.")
            width, height = image.size
            if max(width, height) > MAX_IMAGE_SIDE or width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Use an image with at most {MAX_IMAGE_SIDE:,} pixels per side "
                    f"and {MAX_IMAGE_PIXELS:,} pixels total."
                )
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Use a single-frame image.")
            if convert_mode is not None:
                image = image.convert(convert_mode)
            elif image.mode == "1":
                image = image.convert("L")
            return np.array(image)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The file could not be decoded as an image.") from exc


def decode_tile(content: bytes) -> np.ndarray:
    return _decode(content, {"JPEG", "PNG"}, {"RGB"}, "JPG or PNG in RGB mode")


def decode_aerial_image(content: bytes) -> np.ndarray:
    """Load a native-size RGB upload for whole-image prediction."""
    return _decode(content, {"JPEG", "PNG"}, {"RGB"}, "JPG or PNG in RGB mode", expected_size=None)


def decode_reference_mask(
    content: bytes, *, expected_size: tuple[int, int] = (TILE_SIZE, TILE_SIZE),
) -> np.ndarray:
    mask = _decode(
        content, {"PNG"}, {"1", "L"}, "black-and-white or grayscale PNG mask", expected_size=expected_size,
    )
    return mask >= MASK_THRESHOLD


def mask_filename(tile_name: str) -> str:
    return PurePath(tile_name).with_suffix(".png").name


def matching_mask_index(tile_name: str, tile_names: list[str], mask_names: list[str]) -> int | None:
    expected = mask_filename(tile_name).casefold()
    if sum(mask_filename(name).casefold() == expected for name in tile_names) > 1:
        raise ValueError("Use distinct filename stems for the aerial tiles.")
    matches = [index for index, name in enumerate(mask_names) if name.casefold() == expected]
    if len(matches) > 1:
        raise ValueError("Keep one reference mask for each aerial tile.")
    return matches[0] if matches else None


def road_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    overlay[mask] = 0.5 * image[mask] + 0.5 * np.array([34, 230, 221])
    return overlay


def encode_mask_png(mask: np.ndarray) -> bytes:
    stream = BytesIO()
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


def sample_pair() -> tuple[np.ndarray, np.ndarray]:
    """Draw a synthetic aerial tile and its aligned reference mask."""
    size = (TILE_SIZE, TILE_SIZE)
    tile, mask = Image.new("RGB", size), Image.new("L", size)
    terrain, roads = ImageDraw.Draw(tile), ImageDraw.Draw(mask)
    rng = np.random.default_rng(42)
    colors = [(85, 105, 65), (120, 124, 80), (149, 126, 79), (85, 101, 83), (170, 151, 105)]
    x_edges = (0, 106, 215, 352, TILE_SIZE)
    y_edges = (0, 83, 196, 291, 407, TILE_SIZE)
    for top, bottom in zip(y_edges, y_edges[1:]):
        for left, right in zip(x_edges, x_edges[1:]):
            color = colors[rng.integers(len(colors))]
            terrain.rectangle((left, top, right, bottom), fill=color, outline=(65, 79, 58), width=2)
            stripe = tuple(channel + 10 for channel in color)
            for x in range(left + 6, right - 4, 7):
                terrain.line((x, top + 4, x, bottom - 4), fill=stripe)

    for _ in range(180):
        x, y = int(rng.integers(10, 118)), int(rng.integers(323, 490))
        radius = int(rng.integers(3, 8))
        terrain.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(48, 75, 54))

    paths = (
        ([(-8, 233), (85, 219), (174, 220), (236, 244), (330, 254), (420, 235), (520, 237)], 13),
        ([(193, -8), (197, 102), (188, 164), (174, 220), (177, 317), (196, 405), (193, 520)], 9),
        ([(330, 254), (356, 309), (353, 400), (398, 463), (403, 520)], 8),
        ([(188, 164), (296, 163), (391, 139), (520, 145)], 7),
    )
    for path, width in paths:
        terrain.line(path, fill=(89, 89, 75), width=width + 4, joint="curve")
    for path, width in paths:
        terrain.line(path, fill=(177, 169, 147), width=width, joint="curve")
        roads.line(path, fill=255, width=width, joint="curve")

    noise = rng.normal(0, 3, (*size, 1))
    image = np.clip(np.asarray(tile) + noise, 0, 255).astype(np.uint8)
    return image, np.asarray(mask) >= MASK_THRESHOLD
