"""Predict and export road masks for uploaded aerial tiles."""

import os
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import streamlit as st

from agamotto.data.catalog import TILE_SIZE
from agamotto.demo import (
    decode_reference_mask,
    decode_tile,
    encode_mask_png,
    mask_filename,
    road_overlay,
    sample_pair,
)

DEFAULT_SELECTION = Path(__file__).resolve().parent / "artifacts" / "road-model-selection.json"


@st.cache_resource(show_spinner=False)
def get_predictor(report_path: Path, device: str):
    from agamotto.inference import load_predictor

    return load_predictor(report_path, device=device)


def show_preview(
    tile_name: str, image: np.ndarray, mask: np.ndarray, *, mask_caption: str = "Predicted mask",
) -> None:
    png = encode_mask_png(mask)
    image_col, mask_col, overlay_col = st.columns(3)
    image_col.image(image, caption="Aerial tile", width="stretch")
    mask_col.image(BytesIO(png), caption=mask_caption, width="stretch", output_format="PNG")
    overlay_col.image(road_overlay(image, mask), caption="Overlay · cyan marks roads", width="stretch")

    metric, download = st.columns([2, 1], vertical_alignment="center")
    metric.metric("Road coverage", f"{mask.mean():.2%}")
    filename = mask_filename(tile_name)
    download.download_button(
        f"Download {filename}", png, file_name=filename, mime="image/png",
        type="primary", on_click="ignore", width="stretch",
    )


def clear_results() -> None:
    st.session_state.pop("predictions", None)


def predict_uploads(tiles) -> None:
    clear_results()
    report_path = Path(os.environ.get("AGAMOTTO_SELECTION", str(DEFAULT_SELECTION))).resolve()
    try:
        with st.spinner("Loading road extraction model…"):
            predictor = get_predictor(report_path, os.environ.get("AGAMOTTO_DEVICE", "auto"))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        st.error(f"Could not load the road extraction model. {exc}")
        return

    stems = Counter(mask_filename(tile.name).casefold() for tile in tiles)
    predictions, errors = {}, []
    progress = st.progress(0, text="Extracting roads…")
    for index, tile in enumerate(tiles):
        try:
            if stems[mask_filename(tile.name).casefold()] > 1:
                raise ValueError("Use distinct filename stems so each mask has a unique filename.")
            image = decode_tile(tile.getvalue())
            predictions[index] = encode_mask_png(predictor.predict(image))
        except (ValueError, RuntimeError) as exc:
            errors.append((tile.name, str(exc)))
        progress.progress((index + 1) / len(tiles), text="Extracting roads…")
    progress.empty()
    st.session_state.predictions = (predictions, errors)


def show_uploads() -> None:
    tiles = st.file_uploader(
        "Aerial tiles", type=["jpg", "jpeg", "png"], accept_multiple_files=True, max_upload_size=4,
        key="aerial_tiles", on_change=clear_results,
        help=f"Choose {TILE_SIZE} × {TILE_SIZE} RGB tiles with distinct filename stems.",
    )
    if st.button("Extract roads", type="primary", disabled=not tiles):
        predict_uploads(tiles)
    if not tiles or "predictions" not in st.session_state:
        return

    predictions, errors = st.session_state.predictions
    for name, error in errors:
        st.error(f"{name}: {error}")
    if not predictions:
        return

    index = st.selectbox("Tile to inspect", list(predictions), format_func=lambda i: tiles[i].name)
    tile = tiles[index]
    show_preview(tile.name, decode_tile(tile.getvalue()), decode_reference_mask(predictions[index]))

    if len(predictions) > 1:
        archive = BytesIO()
        with ZipFile(archive, "w") as masks:
            for index, png in predictions.items():
                masks.writestr(mask_filename(tiles[index].name), png)
        st.download_button(
            "Download all masks", archive.getvalue(), file_name="road_masks.zip",
            mime="application/zip", on_click="ignore",
        )


def main() -> None:
    st.set_page_config(page_title="Agamotto | Road extraction", layout="wide")
    st.html(
        f"""
        <style>
        .block-container {{ max-width: 1180px; }}
        .agamotto-header {{
            display: grid;
            gap: 0.65rem;
            background: linear-gradient(115deg, #0e2931, #174b47);
            color: #f1faf7;
            border: 1px solid #3e736c;
            border-radius: 18px;
            padding: clamp(20px, 3vw, 34px);
            margin-bottom: 0.8rem;
        }}
        .agamotto-header h1 {{
            color: inherit;
            font-size: clamp(2rem, 5vw, 3rem);
            margin: 0;
            padding: 0;
        }}
        .agamotto-header p {{ color: #c9e5dc; margin: 0; }}
        .agamotto-name {{ letter-spacing: 0.12em; font-size: 0.8rem; font-weight: 650; }}
        </style>
        <header class="agamotto-header">
            <p class="agamotto-name">AGAMOTTO</p>
            <h1>Road extraction</h1>
            <p>Extract road masks from {TILE_SIZE} × {TILE_SIZE} aerial tiles.</p>
        </header>
        """
    )
    source = st.radio("Tile source", ["Upload tiles", "Built-in sample"], horizontal=True)
    if source == "Built-in sample":
        st.caption("Synthetic aerial tile with an aligned reference mask.")
        show_preview("sample.jpg", *sample_pair(), mask_caption="Binary reference mask")
    else:
        show_uploads()


if __name__ == "__main__":
    main()
