"""Click to plan a route on the Streamlit road overlay."""

import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

from .demo import road_overlay
from .flood import flood_overlay


@st.cache_data(show_spinner=False, max_entries=32)
def _route_graph(roads: np.ndarray, water: np.ndarray | None):
    from .routing import build_road_graph

    return build_road_graph(roads, water)


def _draw_route(overlay, selected, route):
    canvas = Image.fromarray(overlay)
    draw = ImageDraw.Draw(canvas)
    if route is not None and len(route.points) > 1:
        draw.line(route.points, fill="#f8fafc", width=6, joint="curve")
        draw.line(route.points, fill="#2356db", width=3, joint="curve")
    points = (route.start, route.end) if route is not None else selected
    for (x, y), label in zip(points, ("S", "E")):
        radius = 9
        cx = min(canvas.width - radius - 1, max(radius, x))
        cy = min(canvas.height - radius - 1, max(radius, y))
        if (cx, cy) != (x, y):
            draw.line(((x, y), (cx, cy)), fill="white", width=2)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                     fill="#17335f", outline="white", width=2)
        draw.text((cx, cy), label, fill="white", anchor="mm")
    return canvas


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
        st.info("No usable roads were found on this tile.")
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
    height, width = roads.shape
    x = min(width - 1, max(0, int(click["x"] * width / click["width"])))
    y = min(height - 1, max(0, int(click["y"] * height / click["height"])))
    state.update(points=[*points, (x, y)] if len(points) < 2 else [(x, y)], click=click)
    st.rerun()
