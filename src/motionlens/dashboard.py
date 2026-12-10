"""Synchronized perspective and bird's-eye views. Run with: motionlens dashboard"""

import json
import math
import sys
import time
from pathlib import Path

import cv2
import plotly.graph_objects as go
import polars as pl
import streamlit as st

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
PALETTE = ["#e4572e", "#2e86de", "#f6ae2d", "#2bb673", "#9b5de5"]
GREY = "#9aa0a6"

st.set_page_config(page_title="MotionLens", layout="wide")
ss = st.session_state


@st.cache_data
def load(path: str, mtime: float) -> pl.DataFrame:
    return pl.read_parquet(path)


def bgr(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


videos = sorted(p.parent.name for p in (ROOT / "bronze").glob("*/observations.parquet"))
if not videos:
    st.error(f"No data under {ROOT}/bronze. Run `motionlens demo` or `motionlens track <video>`.")
    st.stop()

video_id = st.sidebar.selectbox("Video", videos)
bronze_run = json.loads((ROOT / "bronze" / video_id / "run.json").read_text())
silver_path = ROOT / "silver" / video_id / "observations.parquet"
calibrated = silver_path.exists()
path = silver_path if calibrated else ROOT / "bronze" / video_id / "observations.parquet"
df = load(str(path), path.stat().st_mtime)
calibration = (
    json.loads((silver_path.parent / "run.json").read_text())["calibration"] if calibrated else {}
)
if not calibrated:
    st.sidebar.warning("No silver data: run `motionlens silver` to get the bird's-eye view.")

frame_ids = df["frame_id"].unique().sort().to_list()
if not frame_ids:
    st.error("This video has no observations.")
    st.stop()
groups = sorted(g for g in df["group_id"].unique().to_list() if g is not None)
colour_of = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(groups)}

# --- controls -------------------------------------------------------------
if ss.get("video") != video_id:
    ss.video, ss.pos = video_id, 0


def step(delta: int) -> None:
    ss.pos = (ss.pos + delta) % len(frame_ids)


def from_slider() -> None:
    ss.pos = frame_ids.index(ss.frame_slider)


selected = st.sidebar.multiselect(
    "Entities (empty = all)", df["track_id"].unique().sort().to_list()
)
trail = st.sidebar.slider("Trajectory history (frames)", 0, 300, 45)
show_trails = st.sidebar.checkbox("Trajectories", True)
show_ids = st.sidebar.checkbox("Track IDs", True)
show_vectors = st.sidebar.checkbox("Direction and speed", True)
only_trusted = st.sidebar.checkbox("Hide unreliable positions", True)

c1, c2, c3, c4 = st.columns([2, 2, 2, 9])
c1.button("◀ Prev", on_click=step, args=(-1,), width="stretch")
c2.button("Next ▶", on_click=step, args=(1,), width="stretch")
playing = c3.toggle("Play")
ss.frame_slider = frame_ids[ss.pos]
c4.select_slider("Frame", frame_ids, key="frame_slider", on_change=from_slider,
                 label_visibility="collapsed")  # fmt: skip

frame_id = frame_ids[ss.pos]
if selected:
    df = df.filter(pl.col("track_id").is_in(selected))
now = df.filter(pl.col("frame_id") == frame_id)
stride = bronze_run["config"]["stride"]
history = df.filter(pl.col("frame_id").is_between(frame_id - trail * stride, frame_id))
timestamp = frame_id * 1000 / bronze_run["video"]["fps"]
st.caption(f"frame {frame_id} · {timestamp / 1000:.2f} s · {now.height} entities · "
           f"layer: {'silver' if calibrated else 'bronze'}")  # fmt: skip

left, right = st.columns(2)

# --- perspective view -------------------------------------------------------
with left:
    st.subheader("Perspective view")
    cap = cv2.VideoCapture(bronze_run["video"]["path"])
    # ponytail: seeking can land a frame or two off on long-GOP codecs. Re-encode
    # the clip with ffmpeg -g 1 if the boxes visibly lag the picture.
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, image = cap.read()
    cap.release()
    if not ok:
        st.warning(f"Cannot read frame {frame_id} from {bronze_run['video']['path']}")
    else:
        seen = history.drop_nulls("image_x").sort("frame_id")
        if show_trails:
            for (_,), t in seen.group_by("track_id"):
                pts = t.select("image_x", "image_y").to_numpy().astype("int32")
                colour = bgr(colour_of.get(t["group_id"][0], GREY))
                cv2.polylines(image, [pts.reshape(-1, 1, 2)], False, colour, 2)
        for r in now.drop_nulls("bbox_x1").iter_rows(named=True):
            colour = bgr(colour_of.get(r["group_id"], GREY))
            x1, y1, x2, y2 = (int(r[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"))
            cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
            cv2.circle(image, (int(r["image_x"]), int(r["image_y"])), 4, (255, 255, 255), -1)
            if show_ids:
                cv2.putText(image, str(r["track_id"]), (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)  # fmt: skip
        for kf in calibration.get("keyframes", []):
            if kf["frame_id"] == frame_id:
                for x, y in kf["image_points"]:
                    cv2.drawMarker(image, (int(x), int(y)), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width="stretch")

# --- bird's-eye view ----------------------------------------------------------
with right:
    st.subheader("Bird's-eye view")
    if not calibrated:
        st.info("Calibrate this video to see world positions.")
    else:
        if only_trusted:
            now = now.filter(pl.col("quality_flag") == "ok")
            history = history.filter(pl.col("quality_flag") == "ok")
        now, history = now.drop_nulls("world_x"), history.drop_nulls("world_x")
        fig = go.Figure()
        bounds = calibration.get("bounds")
        if bounds:
            fig.add_shape(type="rect", x0=bounds[0], y0=bounds[1], x1=bounds[2], y1=bounds[3],
                          line={"color": "white", "width": 2}, fillcolor="#2d6a3e", layer="below")  # fmt: skip
        for group in [*groups, None]:
            colour = colour_of.get(group, GREY)
            is_group = (
                pl.col("group_id").is_null() if group is None else pl.col("group_id") == group
            )
            g_now, g_hist = now.filter(is_group), history.filter(is_group).sort("frame_id")
            if g_now.height == 0:
                continue
            if show_trails:
                xs, ys = [], []
                for (_,), t in g_hist.group_by("track_id"):
                    xs += [*t["world_x"].to_list(), None]
                    ys += [*t["world_y"].to_list(), None]
                fig.add_scatter(x=xs, y=ys, mode="lines", line={"color": colour, "width": 1.5},
                                opacity=0.6, hoverinfo="skip", showlegend=False)  # fmt: skip
            if show_vectors:
                xs, ys = [], []
                for r in g_now.drop_nulls("velocity").iter_rows(named=True):
                    rad = math.radians(r["movement_direction"])
                    reach = 0.5 * r["velocity"]  # arrow length = distance covered in 0.5 s
                    xs += [r["world_x"], r["world_x"] + reach * math.cos(rad), None]
                    ys += [r["world_y"], r["world_y"] + reach * math.sin(rad), None]
                fig.add_scatter(x=xs, y=ys, mode="lines", line={"color": "white", "width": 2},
                                hoverinfo="skip", showlegend=False)  # fmt: skip
            fig.add_scatter(
                x=g_now["world_x"], y=g_now["world_y"],
                mode="markers+text" if show_ids else "markers",
                text=g_now["track_id"], textposition="top center",
                textfont={"color": "white", "size": 11},
                marker={"color": colour, "size": 13, "line": {"color": "white", "width": 1}},
                name=group or "no group",
                customdata=g_now.select(pl.col("velocity").fill_null(0)).to_numpy(),
                hovertemplate="track %{text}<br>x %{x:.1f}, y %{y:.1f}<br>"
                              "speed %{customdata[0]:.1f}/s<extra></extra>",
            )  # fmt: skip
        if bounds:
            fig.update_xaxes(range=[bounds[0] - 3, bounds[2] + 3])
            fig.update_yaxes(range=[bounds[1] - 3, bounds[3] + 3])
        fig.update_xaxes(showgrid=True, dtick=10, gridcolor="rgba(255,255,255,0.25)",
                         title=calibration.get("units", "world units"), zeroline=False,
                         constrain="domain")  # fmt: skip
        fig.update_yaxes(showgrid=False, scaleanchor="x", zeroline=False, constrain="domain")
        fig.update_layout(height=460, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                          plot_bgcolor="#1f4d2c", legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"})  # fmt: skip
        st.plotly_chart(fig, width="stretch")

with st.expander("Rows at this frame"):
    st.dataframe(
        now.select("track_id", "entity_class", "group_id", "world_x", "world_y", "velocity",
                   "movement_direction", "reprojection_error", "position_source",
                   "quality_flag"),
        width="stretch",
    )  # fmt: skip

if playing:
    time.sleep(0.08)
    step(1)
    st.rerun()
