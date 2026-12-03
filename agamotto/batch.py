"""Match directory uploads and export full-size road results."""

from collections import Counter
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

from PIL import Image

from .demo import decode_aerial_image, decode_reference_mask, road_overlay
from .flood import decode_flood_mask, flood_overlay


def folder_paths(names: list[str]) -> list[str]:
    """Remove the selected root folder while keeping the path inside it."""
    paths = []
    for name in names:
        parts = name.replace("\\", "/").split("/")
        if any(part in ("", ".", "..") or ":" in part or "\x00" in part for part in parts):
            raise ValueError(f"Invalid folder upload path: {name!r}")
        paths.append("/".join(parts[1:] if len(parts) > 1 else parts))
    return paths


def match_folder_masks(images: list[str], masks: list[str]) -> tuple[dict[int, int], list[str]]:
    """Match _flood masks, including PNG masks for JPEG images, before exact names."""
    mask_indices = {path: index for index, path in enumerate(masks)}
    if len(mask_indices) != len(masks):
        raise ValueError("The mask folder contains more than one upload for the same relative path.")

    suffixed_paths = []
    jpeg_png_paths = []
    for name in images:
        path = PurePosixPath(name)
        suffixed = path.with_name(f"{path.stem}_flood{path.suffix}")
        suffixed_paths.append(suffixed.as_posix())
        is_jpeg = path.suffix.lower() in {".jpg", ".jpeg"}
        jpeg_png_paths.append(suffixed.with_suffix(".png").as_posix() if is_jpeg else None)

    pairs = {}
    for candidates in (suffixed_paths, jpeg_png_paths, images):
        available = [
            (index, path) for index, path in enumerate(candidates)
            if path is not None and index not in pairs and path in mask_indices
        ]
        occurrences = Counter(path for _, path in available)
        for index, path in available:
            if occurrences[path] == 1:
                pairs[index] = mask_indices.pop(path)
    return pairs, list(mask_indices)


def folder_output_names(paths: list[str]) -> list[str]:
    sources = [PurePosixPath(path) for path in paths]
    occupied = {parent.as_posix().casefold() for source in sources for parent in source.parents}
    output_names = [""] * len(sources)
    # Preserve existing PNG names when a JPEG has the same stem.
    for index in sorted(range(len(sources)), key=lambda i: sources[i].suffix.lower() != ".png"):
        source = sources[index]
        output = source.with_suffix(".png")
        number = 2
        while output.as_posix().casefold() in occupied:
            output = source.with_name(f"{source.stem} ({number}).png")
            number += 1
        name = output.as_posix()
        occupied.add(name.casefold())
        output_names[index] = name
    return output_names


def export_folder_results(
    tiles: list[BytesIO], floods: list[BytesIO], output_names: list[str],
    predictions: dict[int, bytes], matches: dict[int, int],
) -> tuple[bytes, dict[int, str]]:
    """Archive binary masks and overlays, with mask errors reported per image."""
    archive = BytesIO()
    errors = {}
    with ZipFile(archive, "w") as results:
        for index, prediction in predictions.items():
            name = output_names[index]
            results.writestr(f"road_masks/{name}", prediction)
            image = decode_aerial_image(tiles[index].getvalue())
            height, width = image.shape[:2]
            size = (width, height)
            roads = decode_reference_mask(prediction, expected_size=size)
            if index in matches:
                try:
                    water = decode_flood_mask(floods[matches[index]].getvalue(), expected_size=size, allow_jpeg=True)
                except ValueError as exc:
                    errors[index] = str(exc)
                    continue
                overlay, _ = flood_overlay(image, roads, water)
            else:
                overlay = road_overlay(image, roads)
            png = BytesIO()
            Image.fromarray(overlay).save(png, format="PNG")
            results.writestr(f"overlays/{name}", png.getvalue())
    return archive.getvalue(), errors
