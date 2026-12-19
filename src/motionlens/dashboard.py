"""Synchronized perspective and bird's-eye views. Run with: motionlens dashboard

Streamlit only picks the video and hands the precomputed data to the viewer
(viewer.html). Playback, drawing and interaction run in the browser, so playing
does not re-run this script or rebuild the page.

`birds_eye_figure` draws the same sport markings to scale (Plotly, equal x/y).
"""

import json
import sys
from pathlib import Path

import plotly.graph_objects as go

from motionlens import registry, viewer
from motionlens.config import load

HEIGHT = 880


def _path(poly) -> str:
    pts = [f"{x:.4f},{y:.4f}" for x, y in poly]
    return "M " + " L ".join(pts)


def birds_eye_figure(cal: dict) -> go.Figure:
    """Bird's-eye field from the sport's markings, labels and zones, to scale."""
    sport = registry.for_calibration(cal)
    bounds = list(cal.get("bounds") or sport.bounds)
    x1, y1, x2, y2 = bounds
    length, width = x2 - x1, y2 - y1
    fig = go.Figure()
    fig.add_shape(
        type="rect", x0=x1, y0=y1, x1=x2, y1=y2,
        line={"color": "white", "width": 2}, fillcolor="#2d6a3e", layer="below",
    )
    for box in sport.zones(length, width).values():
        fig.add_shape(
            type="rect",
            x0=box[0] + x1, y0=box[1] + y1, x1=box[2] + x1, y1=box[3] + y1,
            line={"width": 0}, fillcolor="rgba(18, 48, 28, 0.55)", layer="below",
        )
    for marking in sport.markings(length, width):
        fig.add_shape(
            type="path", path=_path(marking + [x1, y1]),
            line={"color": "white", "width": 1.5}, layer="below",
        )
    for lab in sport.labels(length, width):
        fig.add_annotation(
            x=lab["x"] + x1, y=lab["y"] + y1, text=str(lab["text"]),
            showarrow=False, font={"color": "white", "size": 12},
        )
    pad = 3.0
    fig.update_xaxes(
        range=[x1 - pad, x2 + pad], showgrid=False, zeroline=False, constrain="domain",
        title=cal.get("units") or sport.units,
    )
    fig.update_yaxes(
        range=[y1 - pad, y2 + pad], scaleanchor="x", scaleratio=1,
        showgrid=False, zeroline=False, constrain="domain",
    )
    fig.update_layout(
        height=460, margin={"l": 10, "r": 10, "t": 30, "b": 10}, plot_bgcolor="#1f4d2c",
    )
    return fig


def run_app() -> None:
    import streamlit as st

    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    config = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None

    st.set_page_config(page_title="MotionLens", layout="wide", initial_sidebar_state="collapsed")
    st.markdown("""<style>
      header[data-testid="stHeader"], footer, #MainMenu { display: none; }
      .block-container { padding: 0.6rem 1rem 0 1rem; max-width: none; }
      [data-testid="stVerticalBlock"] { gap: 0.4rem; }
    </style>""", unsafe_allow_html=True)  # fmt: skip

    videos = sorted(p.parent.name for p in (root / "bronze").glob("*/observations.parquet"))
    if not videos:
        st.error(f"No data under {root}/bronze. Run `motionlens demo` or `motionlens track <video>`.")
        st.stop()

    left, right = st.columns([2, 7])
    video_id = left.selectbox("Video", videos, label_visibility="collapsed")

    @st.cache_data(show_spinner="Preparing the viewer…")
    def build(video_id: str, stamp: tuple) -> str:
        cfg = load(config)
        data = viewer.payload(root, video_id, cfg)
        run = json.loads((root / "bronze" / video_id / "run.json").read_text())
        clip = viewer.playable_video(run["video"]["path"], root / "bronze" / video_id / "preview.mp4")
        return viewer.page(data, clip)

    # Rebuild when any layer of this video, or the viewer itself, changes on disk.
    stamp = tuple(p.stat().st_mtime for layer in ("bronze", "silver", "gold")
                  for p in sorted((root / layer / video_id).glob("*")) if p.is_file())  # fmt: skip
    stamp += (Path(viewer.__file__).with_name("viewer.html").stat().st_mtime,)
    right.caption("Space play/pause · ←/→ frame · Shift+←/→ 1 s · 1/2/3 mode · Esc deselect")
    st.iframe(build(video_id, stamp), height=HEIGHT)  # our own generated page, not user input


if __name__ == "__main__":
    run_app()
