"""Preview a sample or an uploaded reference mask in Streamlit."""

from io import BytesIO

import numpy as np
import streamlit as st

from agamotto.data.catalog import TILE_SIZE
from agamotto.demo import (
    decode_reference_mask,
    decode_tile,
    encode_mask_png,
    mask_filename,
    matching_mask_index,
    road_overlay,
    sample_pair,
)


def show_preview(tile_name: str, image: np.ndarray, mask: np.ndarray) -> None:
    png = encode_mask_png(mask)
    image_col, mask_col, overlay_col = st.columns(3)
    image_col.image(image, caption="Aerial tile", width="stretch")
    mask_col.image(BytesIO(png), caption="Binary reference mask", width="stretch", output_format="PNG")
    overlay_col.image(road_overlay(image, mask), caption="Overlay · cyan marks roads", width="stretch")

    metric, download = st.columns([2, 1], vertical_alignment="center")
    metric.metric("Road coverage", f"{mask.mean():.2%}")
    filename = mask_filename(tile_name)
    download.download_button(
        f"Download {filename}", png, file_name=filename, mime="image/png",
        type="primary", on_click="ignore", width="stretch",
    )


def show_uploads() -> None:
    tiles_col, masks_col = st.columns(2)
    tiles = tiles_col.file_uploader(
        "Aerial tiles", type=["jpg", "jpeg", "png"], accept_multiple_files=True, max_upload_size=4,
    )
    masks = masks_col.file_uploader(
        "Reference masks", type=["png"], accept_multiple_files=True, max_upload_size=4,
        help="Match the tile's filename stem. For tile_001.jpg, upload tile_001.png.",
    )
    if not tiles:
        st.info(f"Upload a {TILE_SIZE} × {TILE_SIZE} RGB tile to begin.")
        return

    names = [tile.name for tile in tiles]
    index = st.selectbox("Tile to inspect", range(len(tiles)), format_func=names.__getitem__)
    if index is None:
        return
    tile = tiles[index]
    try:
        image = decode_tile(tile.getvalue())
    except ValueError as exc:
        st.error(f"Unable to open the aerial tile. {exc}")
        return

    try:
        mask_index = matching_mask_index(tile.name, names, [mask.name for mask in masks])
        if mask_index is None:
            st.info("Upload the matching reference mask to see the overlay.")
            st.text(f"Expected mask file  {mask_filename(tile.name)}")
            st.image(image, caption="Aerial tile", width=TILE_SIZE)
            return
        mask = decode_reference_mask(masks[mask_index].getvalue())
    except ValueError as exc:
        st.error(f"Unable to display the reference mask. {exc}")
        st.image(image, caption="Aerial tile", width=TILE_SIZE)
        return
    show_preview(tile.name, image, mask)


def main() -> None:
    st.set_page_config(page_title="Agamotto | Road mask preview", layout="wide")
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
            <h1>Road mask preview</h1>
            <p>Inspect reference masks on {TILE_SIZE} × {TILE_SIZE} aerial tiles.</p>
        </header>
        """
    )
    source = st.radio("Preview source", ["Built-in sample", "Upload tiles"], horizontal=True)
    if source == "Built-in sample":
        st.caption("Synthetic aerial tile with an aligned reference mask.")
        show_preview("sample.jpg", *sample_pair())
    else:
        show_uploads()


if __name__ == "__main__":
    main()
