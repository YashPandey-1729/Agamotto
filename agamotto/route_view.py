"""Click to plan a route on the Streamlit road overlay."""

import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

from .demo import road_overlay
from .flood import flood_overlay

ROUTE_PREVIEW_SIDE = 960


@st.cache_data(show_spinner=False, max_entries=32)
def _route_graph(roads: np.ndarray, water: np.ndarray | None):
    from .routing import build_road_graph

    return build_road_graph(roads, water)


def _draw_route(overlay, selected, route):
    canvas = Image.fromarray(overlay)
    width, height = canvas.size
    canvas.thumbnail((ROUTE_PREVIEW_SIDE, ROUTE_PREVIEW_SIDE), Image.Resampling.LANCZOS)

    def to_preview(points):
        return [(x * canvas.width // width, y * canvas.height // height) for x, y in points]

    draw = ImageDraw.Draw(canvas)
    if route is not None and len(route.points) > 1:
        path = to_preview(route.points)
        draw.line(path, fill="#f8fafc", width=6, joint="curve")
        draw.line(path, fill="#2356db", width=3, joint="curve")
    points = (route.start, route.end) if route is not None else selected
    radius = min(9, (min(canvas.size) - 1) // 2)
    for (x, y), label in zip(to_preview(points), ("S", "E")):
        cx = min(canvas.width - radius - 1, max(radius, x))
        cy = min(canvas.height - radius - 1, max(radius, y))
        if (cx, cy) != (x, y):
            draw.line(((x, y), (cx, cy)), fill="white", width=2)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                     fill="#17335f", outline="white", width=2)
        if radius >= 6:
            draw.text((cx, cy), label, fill="white", anchor="mm")
    return canvas


def _native_point(click: dict, shape: tuple[int, int]) -> tuple[int, int]:
    """Map a browser click to the full-size road graph, including scaled previews."""
    height, width = shape
    x = min(width - 1, max(0, int(click["x"] * width / click["width"])))
    y = min(height - 1, max(0, int(click["y"] * height / click["height"])))
    return x, y


def show_route_planner(image: np.ndarray, roads: np.ndarray, water: np.ndarray | None, *, key: str) -> None:
    if not st.checkbox("Plan a route", key=f"route-toggle:{key}"):
        return
    try:
        from streamlit_image_coordinates import streamlit_image_coordinates

        from .routing import find_route
    except ImportError:
        st.error("Install the routing dependencies from requirements-demo.txt to use the route planner.")
        return

    graph = _route_graph(roads, water)
    if not graph.centerline.any():
        st.info("No usable roads were found in this image.")
        return
    state_key = f"route-state:{key}"
    state = st.session_state.setdefault(state_key, {"points": [], "click": None, "version": 0})
    if st.button("Clear route points", key=f"route-clear:{key}", disabled=not state["points"]):
        state.update(points=[], click=None, version=state["version"] + 1)
    points = state["points"]
    prompt = ("Click near a road to set the start point." if not points else
              "Click near a road to set the destination." if len(points) == 1 else
              "Click again to choose a new start point.")
    st.caption(prompt)

    route = None
    if len(points) == 2:
        try:
            route = find_route(graph, *points)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            st.metric("Route length", f"{route.length:.1f} px")
            st.caption("S and E mark the points snapped to the road centerline.")
    overlay = road_overlay(image, roads) if water is None else flood_overlay(image, roads, water)[0]
    click = streamlit_image_coordinates(
        _draw_route(overlay, points, route), width="content", cursor="crosshair",
        key=f"route-image:{key}:{state['version']}", image_format="JPEG", jpeg_quality=90,
    )
    if click is None or click == state["click"] or click["width"] <= 0 or click["height"] <= 0:
        return
    point = _native_point(click, roads.shape)
    state.update(points=[*points, point] if len(points) < 2 else [point], click=click)
    st.rerun()
