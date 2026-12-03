"""Predict and export road masks for uploaded aerial images."""

import os
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from zlib import compress, decompress

import numpy as np
import streamlit as st

from agamotto.batch import export_folder_results, folder_output_names, folder_paths, match_folder_masks
from agamotto.change import change_overlay, compare_road_masks
from agamotto.data.catalog import TILE_SIZE
from agamotto.demo import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_UPLOAD_MB,
    decode_aerial_image,
    decode_reference_mask,
    decode_tile,
    encode_mask_png,
    mask_filename,
    road_overlay,
    sample_pair,
)
from agamotto.flood import decode_flood_mask, flood_overlay, match_flood_masks
from agamotto.route_view import show_route_planner

DEFAULT_SELECTION = Path(__file__).resolve().parent / "artifacts" / "road-model-selection.json"
IMAGE_TYPES = ["jpg", "jpeg", "png"]


@st.cache_resource(show_spinner=False)
def get_predictor(report_path: Path, device: str):
    from agamotto.inference import load_predictor

    return load_predictor(report_path, device=device)


def load_upload_predictor():
    report_path = Path(os.environ.get("AGAMOTTO_SELECTION", str(DEFAULT_SELECTION))).resolve()
    try:
        with st.spinner("Loading road extraction model…"):
            return get_predictor(report_path, os.environ.get("AGAMOTTO_DEVICE", "auto"))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        st.error(f"Could not load the road extraction model. {exc}")
        return None


def show_preview(
    tile_name: str, image: np.ndarray, mask: np.ndarray, *, mask_caption: str = "Predicted mask",
    water: np.ndarray | None = None,
) -> None:
    png = encode_mask_png(mask)
    if water is None:
        image_col, mask_col, overlay_col = st.columns(3)
    else:
        image_col, mask_col, flood_col, overlay_col = st.columns(4)
        flood_col.image(
            BytesIO(encode_mask_png(water)), caption="Flood mask · white marks water",
            width="stretch", output_format="PNG",
        )
    image_col.image(image, caption="Aerial image", width="stretch")
    mask_col.image(BytesIO(png), caption=mask_caption, width="stretch", output_format="PNG")
    if water is None:
        overlay_col.image(road_overlay(image, mask), caption="Overlay · cyan marks roads", width="stretch")
        metric, download = st.columns([2, 1], vertical_alignment="center")
    else:
        overlay, usable_fraction = flood_overlay(image, mask, water)
        overlay_col.image(overlay, caption="Flood overlay", width="stretch")
        overlay_col.caption("Green = usable roads · Red = submerged roads")
        metric, usable, download = st.columns([1, 1, 1], vertical_alignment="center")
        usable.metric(
            "Usable roads",
            "N/A" if usable_fraction is None else f"{usable_fraction:.2%}",
            help="Share of predicted road pixels outside the flood mask. N/A means no roads were predicted.",
        )

    metric.metric("Road coverage", f"{mask.mean():.2%}")
    filename = mask_filename(tile_name)
    download.download_button(
        f"Download {filename}", png, file_name=filename, mime="image/png",
        type="primary", on_click="ignore", width="stretch",
    )


def clear_folder_exports() -> None:
    st.session_state.pop("folder_exports", None)


def clear_results() -> None:
    clear_folder_exports()
    st.session_state.pop("predictions", None)
    st.session_state.pop("gap_repair_inputs", None)
    st.session_state["route-upload-version"] = st.session_state.get("route-upload-version", 0) + 1
    for key in list(st.session_state):
        if key.startswith("route-state:upload:"):
            del st.session_state[key]


def predict_uploads(tiles, output_names: list[str]) -> None:
    clear_results()
    predictor = load_upload_predictor()
    if predictor is None:
        return

    names = [name.casefold() for name in output_names]
    occurrences = Counter(names)
    predictions, probability_maps, errors = {}, {}, []
    progress = st.progress(0, text="Extracting roads…")
    for index, tile in enumerate(tiles):
        try:
            if occurrences[names[index]] > 1:
                raise ValueError("Use distinct filename stems so each mask has a unique filename.")
            image = decode_aerial_image(tile.getvalue())
            probabilities = predictor.predict_image_probabilities(image)
            predictions[index] = encode_mask_png(probabilities >= predictor.threshold)
            probability_maps[index] = compress(probabilities.tobytes(), level=1)
        except (ValueError, RuntimeError) as exc:
            errors.append((tile.name, str(exc)))
        progress.progress((index + 1) / len(tiles), text="Extracting roads…")
    progress.empty()
    st.session_state.gap_repair_inputs = (probability_maps, predictor.threshold)
    st.session_state.predictions = (predictions, errors)


def show_gap_repairs(
    image: np.ndarray, mask: np.ndarray, compressed_probabilities: bytes, threshold: float,
    *, water: np.ndarray | None, has_uploaded_flood_masks: bool,
) -> None:
    if has_uploaded_flood_masks and water is None:
        st.info("Gap repair requires a valid matching flood mask for this tile.")
        return
    if water is None:
        st.caption("Upload a flood mask to check proposed connections for water.")

    try:
        from agamotto.repair import repair_gaps
    except ImportError:
        st.error("Install the app dependencies to preview gap repair.")
        return

    probabilities = np.frombuffer(decompress(compressed_probabilities), dtype=np.float32).reshape(mask.shape)
    result = repair_gaps(mask, probabilities, water=water, threshold=threshold)
    if not result.bridges:
        st.caption("No supported gaps found.")
        return

    overlay = road_overlay(image, mask)
    overlay[result.added] = (255, 176, 52)
    segments, preview = st.columns(2)
    segments.image(BytesIO(encode_mask_png(result.added)), caption="Proposed connections only", width="stretch")
    preview.image(overlay, caption="Cyan marks predicted roads · Orange marks proposed connections", width="stretch")
    count = len(result.bridges)
    st.caption(f"{count} proposed {'connection' if count == 1 else 'connections'}")


def show_uploads(*, directory: bool = False) -> None:
    aerial_upload, flood_upload = st.columns(2)
    multiple = "directory" if directory else True
    aerial_help = "RGB JPG or PNG. " if directory else "RGB JPG or PNG with distinct filename stems. "
    tiles = aerial_upload.file_uploader(
        "Aerial image folder" if directory else "Aerial images",
        type=IMAGE_TYPES, accept_multiple_files=multiple, max_upload_size=MAX_UPLOAD_MB,
        key="aerial_folder" if directory else "aerial_tiles", on_change=clear_results,
        help=(f"{aerial_help}Up to {MAX_IMAGE_SIDE:,} pixels per side "
              f"and {MAX_IMAGE_PIXELS:,} pixels total per image."),
    )
    floods = flood_upload.file_uploader(
        "Flood mask folder (optional)" if directory else "Flood masks (optional)",
        type=IMAGE_TYPES if directory else ["png"], accept_multiple_files=multiple, max_upload_size=MAX_UPLOAD_MB,
        key="flood_folder" if directory else "flood_masks", on_change=clear_folder_exports if directory else None,
        help=("White pixels mark water. For test_001.jpg, use test_001_flood.png in the same relative "
              "subfolder and with the same dimensions."
              if directory else "White pixels mark water. Match the image dimensions and filename stem, "
              "for example tile_001_flood.png."),
    )
    tile_names = [tile.name for tile in tiles]
    flood_names = [flood.name for flood in floods]
    if directory:
        try:
            tile_names = folder_paths(tile_names)
            flood_names = folder_paths(flood_names)
            matches, unmatched = match_folder_masks(tile_names, flood_names)
        except ValueError as exc:
            st.error(str(exc))
            return
        output_names = folder_output_names(tile_names)
        warnings = [f"Flood mask '{name}' is unpaired." for name in unmatched]
    else:
        output_names = [mask_filename(name) for name in tile_names]
        matches, warnings = match_flood_masks(tile_names, flood_names)

    label = "Process all images" if directory else "Extract roads"
    if st.button(label, type="primary", disabled=not tiles):
        predict_uploads(tiles, output_names)
    if not tiles or "predictions" not in st.session_state:
        return

    predictions, errors = st.session_state.predictions
    for name, error in errors:
        st.error(f"{name}: {error}")
    if not predictions:
        return

    for warning in warnings:
        st.warning(warning)

    flood_errors = {}
    if directory:
        if "folder_exports" not in st.session_state:
            with st.spinner("Preparing output images…"):
                st.session_state.folder_exports = export_folder_results(tiles, floods, output_names, predictions, matches)
        archive, flood_errors = st.session_state.folder_exports
        for index, error in flood_errors.items():
            st.error(f"{tile_names[index]}: {error} Only the binary road mask was exported for this image.")
        st.download_button(
            "Download all output images", archive, file_name="agamotto_results.zip",
            mime="application/zip", on_click="ignore",
        )

    index = st.selectbox("Image to inspect", list(predictions), format_func=lambda i: tile_names[i])
    tile = tiles[index]
    image = decode_aerial_image(tile.getvalue())
    height, width = image.shape[:2]
    expected_size = (width, height)
    roads = decode_reference_mask(predictions[index], expected_size=expected_size)
    water = None
    invalid_flood = index in flood_errors
    if index in matches and not invalid_flood:
        flood = floods[matches[index]]
        try:
            water = decode_flood_mask(flood.getvalue(), expected_size=expected_size, allow_jpeg=directory)
        except ValueError as exc:
            invalid_flood = True
            st.error(f"{flood.name}: {exc}")
    if directory and index not in matches:
        st.caption("No matching flood mask. Treating this image as dry.")
    elif not directory and floods and index not in matches:
        st.caption("No flood mask matched this tile.")
    show_preview(output_names[index], image, roads, water=water)
    if "gap_repair_inputs" in st.session_state and st.checkbox(
        "Preview gap repair", help="Show proposed road connections in a separate preview.",
    ):
        probability_maps, threshold = st.session_state.gap_repair_inputs
        show_gap_repairs(
            image, roads, probability_maps[index], threshold,
            water=water, has_uploaded_flood_masks=invalid_flood if directory else bool(floods),
        )
    if not invalid_flood:
        version = st.session_state.get("route-upload-version", 0)
        show_route_planner(image, roads, water, key=f"upload:{version}:{index}")

    if not directory and len(predictions) > 1:
        archive = BytesIO()
        with ZipFile(archive, "w") as masks:
            for index, png in predictions.items():
                masks.writestr(output_names[index], png)
        st.download_button(
            "Download all masks", archive.getvalue(), file_name="road_masks.zip",
            mime="application/zip", on_click="ignore",
        )


def clear_road_comparison() -> None:
    st.session_state.pop("road_comparison", None)


def predict_photo_pair(before_photo, after_photo) -> None:
    clear_road_comparison()
    images = []
    for photo, label in ((before_photo, "Before photo"), (after_photo, "After photo")):
        try:
            images.append(decode_tile(photo.getvalue()))
        except ValueError as exc:
            st.error(f"{label}: {exc}")
            return
    predictor = load_upload_predictor()
    if predictor is None:
        return
    before, after = images
    try:
        with st.spinner("Predicting roads in both photos…"):
            before_mask = predictor.predict(before)
            after_mask = predictor.predict(after)
    except (ValueError, RuntimeError) as exc:
        st.error(f"Could not compare the photos. {exc}")
        return
    st.session_state.road_comparison = (before, after, before_mask, after_mask)


def show_before_after() -> None:
    st.caption(f"Use two aligned {TILE_SIZE} × {TILE_SIZE} RGB photos of the same area and crop.")
    uploads = st.columns(2)
    before_photo = uploads[0].file_uploader(
        "Before photo", type=["jpg", "jpeg", "png"], max_upload_size=4,
        key="before_photo", on_change=clear_road_comparison,
    )
    after_photo = uploads[1].file_uploader(
        "After photo", type=["jpg", "jpeg", "png"], max_upload_size=4,
        key="after_photo", on_change=clear_road_comparison,
    )
    pair_ready = before_photo is not None and after_photo is not None
    if st.button("Compare road masks", type="primary", disabled=not pair_ready):
        predict_photo_pair(before_photo, after_photo)
    if not pair_ready or "road_comparison" not in st.session_state:
        return

    before, after, before_mask, after_mask = st.session_state.road_comparison
    change = compare_road_masks(before_mask, after_mask)
    before_view, after_view, change_view = st.columns(3)
    before_view.image(before, caption="Before", width="stretch")
    after_view.image(after, caption="After", width="stretch")
    change_view.image(change_overlay(after, change), caption="Road change overlay", width="stretch")
    before_view.image(encode_mask_png(before_mask), caption="Before road mask", width="stretch", output_format="PNG")
    after_view.image(encode_mask_png(after_mask), caption="After road mask", width="stretch", output_format="PNG")
    change_view.caption("Red = roads missing after · Cyan = newly detected roads")
    change_view.metric(
        "Potentially affected roads", "N/A" if change.lost_fraction is None else f"{change.lost_fraction:.2%}",
        help="Share of road pixels detected before that are missing after. N/A means no roads were detected before.",
    )
    stem = Path(mask_filename(after_photo.name)).stem
    change_view.download_button(
        "Download road-loss mask", encode_mask_png(change.lost), file_name=f"{stem}_road_loss.png",
        mime="image/png", on_click="ignore",
    )


def main() -> None:
    st.set_page_config(page_title="Agamotto | Road extraction", layout="wide")
    st.html(
        """
        <style>
        .block-container { max-width: 1180px; }
        .agamotto-header {
            display: grid;
            gap: 0.65rem;
            background: linear-gradient(115deg, #0e2931, #174b47);
            color: #f1faf7;
            border: 1px solid #3e736c;
            border-radius: 18px;
            padding: clamp(20px, 3vw, 34px);
            margin-bottom: 0.8rem;
        }
        .agamotto-header h1 {
            color: inherit;
            font-size: clamp(2rem, 5vw, 3rem);
            margin: 0;
            padding: 0;
        }
        .agamotto-header p { color: #c9e5dc; margin: 0; }
        .agamotto-name { letter-spacing: 0.12em; font-size: 0.8rem; font-weight: 650; }
        </style>
        <header class="agamotto-header">
            <p class="agamotto-name">AGAMOTTO</p>
            <h1>Road extraction</h1>
            <p>Extract road masks and plan routes from aerial images.</p>
        </header>
        """
    )
    source = st.radio(
        "Image source", ["Upload images", "Upload folders", "Built-in sample", "Before / after"],
        horizontal=True, on_change=clear_results,
    )
    if source == "Built-in sample":
        st.caption("Synthetic aerial tile with an aligned reference mask.")
        image, roads = sample_pair()
        show_preview("sample.jpg", image, roads, mask_caption="Binary reference mask")
        show_route_planner(image, roads, None, key="sample")
    elif source == "Before / after":
        show_before_after()
    else:
        show_uploads(directory=source == "Upload folders")


if __name__ == "__main__":
    main()
