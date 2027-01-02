"""Synchronized perspective and bird's-eye views. Run with: motionlens dashboard

Streamlit only picks the video and the rules, then hands the precomputed data to
the viewer (viewer.html). Playback, drawing and interaction run in the browser,
so playing does not re-run this script or rebuild the page.

`birds_eye_figure` draws the same sport markings to scale (Plotly, equal x/y).
Changing Rules writes the calibration file and re-runs silver and gold.
Debug mode annotates a keyframe in the browser and saves it through
`annotate.save_keyframe`.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import plotly.graph_objects as go

from motionlens import calibrate, registry, stages, viewer
from motionlens.annotate import (
    collect_annotations,
    constraint_count,
    keyframe_quality,
    read_frame,
    save_keyframe,
)
from motionlens.config import Config, load

HEIGHT = 880


def calibration_path(root: str | Path, video_id: str) -> Path:
    """Where this video's calibration file lives under the data root."""
    return Path(root) / "calibrations" / f"{video_id}.json"


def video_calibration(root: str | Path, video_id: str) -> dict:
    """The video's calibration, from its file or from the last silver run."""
    path = calibration_path(root, video_id)
    if path.exists():
        return calibrate.load(path)
    silver_run = Path(root) / "silver" / video_id / "run.json"
    if silver_run.exists():
        return json.loads(silver_run.read_text()).get("calibration") or {}
    return {}


def apply_rules(root: str | Path, video_id: str, rules: str, cfg: Config) -> dict:
    """Save `rules` for this video, then re-run silver and gold so the views follow."""
    root = Path(root)
    path = calibration_path(root, video_id)
    if not path.exists():
        cal = video_calibration(root, video_id)
        if not cal.get("keyframes"):
            raise FileNotFoundError(f"no calibration for {video_id}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cal, indent=1))
    calibrate.save_rules(path, rules)
    cfg = replace(cfg, out_dir=str(root))
    stages.silver(video_id, path, cfg)
    gold_dir = root / "gold" / video_id
    if gold_dir.exists():
        for leftover in gold_dir.glob("*.parquet"):
            leftover.unlink()
    stages.gold(video_id, cfg)
    return calibrate.load(path)


def video_meta(root: str | Path, video_id: str) -> dict:
    """Bronze metadata for this video: path, fps, size, frame count."""
    run = json.loads((Path(root) / "bronze" / video_id / "run.json").read_text())
    return run["video"]


def debug_calibration(root: str | Path, video_id: str, rules: str | None = None) -> dict:
    """Calibration context for Debug mode: existing file, else the chosen sport."""
    cal = dict(video_calibration(root, video_id) or {})
    if rules and not cal.get("rules"):
        cal["rules"] = registry.get(rules).key
    sport = registry.for_calibration(cal)
    cal.setdefault("bounds", list(sport.bounds))
    cal.setdefault("units", sport.units)
    cal.setdefault("video_id", video_id)
    cal.setdefault("calibration_id", video_id)
    cal.setdefault("keyframes", [])
    return cal


def debug_markings(root: str | Path, video_id: str, rules: str | None = None) -> list[dict]:
    """The active sport's named lines and circles for Debug-mode assignment."""
    return calibrate.annotation_markings(debug_calibration(root, video_id, rules))


def frame_click_xy(click: dict, frame_width: int, frame_height: int) -> list[float]:
    """Map a displayed-image click back to original frame pixels."""
    width = float(click.get("width") or frame_width)
    height = float(click.get("height") or frame_height)
    x = float(click["x"]) * frame_width / width
    y = float(click["y"]) * frame_height / height
    return [x, y]


def draw_debug_clicks(image, identified: list[dict]):
    """Copy of a BGR frame with numbered click markers for the Debug view."""
    view = image.copy()
    for i, item in enumerate(identified, 1):
        px, py = round(item["image_point"][0]), round(item["image_point"][1])
        cv2.circle(view, (px, py), 5, (0, 255, 255), -1)
        cv2.putText(
            view, str(i), (px + 8, py - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
        )
    return view


def save_debug_keyframe(
    root: str | Path,
    video_id: str,
    frame_id: int,
    identified: list[dict],
    *,
    max_rmse: float,
    rules: str | None = None,
) -> dict:
    """Save a Debug-mode keyframe through `save_keyframe` and report fit quality."""
    path = calibration_path(root, video_id)
    cal = debug_calibration(root, video_id, rules)
    marks = calibrate.annotation_markings(cal)
    image_points, world_points, lines, circles = collect_annotations(identified, marks)
    dof = constraint_count(image_points, lines, circles)
    if dof < 8:
        raise ValueError(
            f"need at least 8 constraints (a landmark counts 2, a line or circle click 1), "
            f"got {dof}; nothing saved"
        )
    rmse = save_keyframe(
        path, video_id, frame_id, image_points, world_points,
        units=cal.get("units"), bounds=cal.get("bounds"),
        rules=cal.get("rules") or rules,
        line_annotations=lines, circle_annotations=circles,
    )
    loaded = calibrate.load(path)
    quality = keyframe_quality(loaded, frame_id, max_rmse)
    return {
        "path": str(path),
        "rmse": quality["rmse"],
        "save_rmse": float(rmse),
        "rejected": quality["rejected"],
        "reason": quality["reason"],
        "keyframe": next(k for k in loaded["keyframes"] if int(k["frame_id"]) == int(frame_id)),
    }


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


def _assignment_label(mark: dict) -> str:
    return f"{mark['kind']}: {mark['label']} ({mark['id']})"


def run_debug(root: Path, video_id: str, rules: str, config: str | None) -> None:
    """Browser keyframe annotation: click the frame, assign markings, save."""
    import streamlit as st
    from streamlit_image_coordinates import streamlit_image_coordinates

    meta = video_meta(root, video_id)
    n_frames = int(meta.get("frame_count") or 1)
    frame_id = int(st.number_input(
        "Frame", min_value=0, max_value=max(n_frames - 1, 0), value=0, step=1,
        key=f"debug-frame:{video_id}",
    ))
    clicks_key = f"debug-clicks:{video_id}:{frame_id}"
    seen_key = f"debug-click-time:{video_id}:{frame_id}"
    result_key = f"debug-result:{video_id}"
    if clicks_key not in st.session_state:
        st.session_state[clicks_key] = []

    try:
        image = read_frame(meta["path"], frame_id)
    except ValueError as exc:
        st.error(str(exc))
        return

    marks = debug_markings(root, video_id, rules)
    identified = st.session_state[clicks_key]
    view = cv2.cvtColor(draw_debug_clicks(image, identified), cv2.COLOR_BGR2RGB)
    st.caption(
        "Click the frame, then assign each click as a landmark or as a line/circle "
        "from the active sport. A landmark counts as two constraints; a line or "
        "circle click counts as one. Need at least 8."
    )
    click = streamlit_image_coordinates(
        view, key=f"debug-image:{video_id}:{frame_id}", cursor="crosshair", width="stretch",
    )
    if click and click.get("unix_time") != st.session_state.get(seen_key):
        st.session_state[seen_key] = click.get("unix_time")
        h, w = image.shape[:2]
        identified.append({"image_point": frame_click_xy(click, w, h)})
        st.session_state[clicks_key] = identified
        st.rerun()

    options = ["Landmark"] + [_assignment_label(m) for m in marks]
    by_label = {_assignment_label(m): m["id"] for m in marks}
    assigned = []
    for i, item in enumerate(identified):
        cols = st.columns([0.4, 1.6, 3.4, 1.3, 1.3])
        cols[0].markdown(f"**{i + 1}**")
        cols[1].caption(f"({item['image_point'][0]:.1f}, {item['image_point'][1]:.1f})")
        choice = cols[2].selectbox(
            f"Click {i + 1}", options, key=f"debug-assign:{video_id}:{frame_id}:{i}",
            label_visibility="collapsed",
        )
        entry = {"image_point": item["image_point"]}
        if choice == "Landmark":
            wx = cols[3].number_input(
                f"x {i + 1}", value=0.0, key=f"debug-wx:{video_id}:{frame_id}:{i}",
                label_visibility="collapsed",
            )
            wy = cols[4].number_input(
                f"y {i + 1}", value=0.0, key=f"debug-wy:{video_id}:{frame_id}:{i}",
                label_visibility="collapsed",
            )
            entry["world"] = [float(wx), float(wy)]
        else:
            entry["marking"] = by_label[choice]
        assigned.append(entry)

    undo, clear, save = st.columns(3)
    if undo.button("Undo last click", disabled=not identified):
        identified.pop()
        st.session_state[clicks_key] = identified
        st.rerun()
    if clear.button("Clear clicks", disabled=not identified):
        st.session_state[clicks_key] = []
        st.rerun()
    just_saved = False
    if save.button("Save keyframe", type="primary"):
        cfg = load(config)
        try:
            result = save_debug_keyframe(
                root, video_id, frame_id, assigned,
                max_rmse=cfg.calibration_max_rmse, rules=rules,
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state[result_key] = result
            just_saved = True
            units = debug_calibration(root, video_id, rules).get("units") or "world units"
            st.success(
                f"Saved keyframe {frame_id} to {result['path']} "
                f"(fit RMSE {result['rmse']:.2f} {units})"
            )
            if result["rejected"]:
                st.error(
                    "This keyframe would be rejected by fit_keyframes. "
                    + (result["reason"] or "Re-annotate it.")
                )

    previous = st.session_state.get(result_key)
    if (
        not just_saved
        and previous
        and previous.get("keyframe", {}).get("frame_id") == frame_id
    ):
        units = debug_calibration(root, video_id, rules).get("units") or "world units"
        st.info(f"Last save: fit RMSE {previous['rmse']:.2f} {units}")
        if previous["rejected"]:
            st.error(
                "This keyframe would be rejected by fit_keyframes. "
                + (previous["reason"] or "Re-annotate it.")
            )


def run_app() -> None:
    import streamlit as st

    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    config = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None

    st.set_page_config(page_title="MotionLens", layout="wide", initial_sidebar_state="expanded")
    st.markdown("""<style>
      header[data-testid="stHeader"], footer, #MainMenu { display: none; }
      .block-container { padding: 0.6rem 1rem 0 1rem; max-width: none; }
      [data-testid="stVerticalBlock"] { gap: 0.4rem; }
    </style>""", unsafe_allow_html=True)  # fmt: skip

    videos = sorted(p.parent.name for p in (root / "bronze").glob("*/observations.parquet"))
    if not videos:
        st.error(f"No data under {root}/bronze. Run `motionlens demo` or `motionlens track <video>`.")
        st.stop()

    video_id = st.sidebar.selectbox("Video", videos)
    sports = registry.list_sports()
    by_key = {sport.key: sport for sport in sports}
    keys = [sport.key for sport in sports]
    current = registry.for_calibration(video_calibration(root, video_id)).key
    rules_key = f"rules:{video_id}"
    if rules_key not in st.session_state:
        st.session_state[rules_key] = current if current in keys else registry.DEFAULT.key
    chosen = st.sidebar.selectbox(
        "Rules",
        keys,
        format_func=lambda key: by_key[key].display_name,
        key=rules_key,
    )
    if chosen != current:
        cfg = replace(load(config), out_dir=str(root))
        try:
            with st.spinner("Re-running silver and gold…"):
                apply_rules(root, video_id, chosen, cfg)
        except (FileNotFoundError, ValueError) as exc:
            st.sidebar.error(str(exc))
            st.stop()
        st.rerun()

    mode = st.sidebar.radio("Mode", ["Viewer", "Debug"], horizontal=True)
    if mode == "Debug":
        run_debug(root, video_id, chosen, config)
        return

    @st.cache_data(show_spinner="Preparing the viewer…")
    def build(video_id: str, stamp: tuple) -> str:
        cfg = load(config)
        data = viewer.payload(root, video_id, cfg)
        run = json.loads((root / "bronze" / video_id / "run.json").read_text())
        clip = viewer.playable_video(run["video"]["path"], root / "bronze" / video_id / "preview.mp4")
        return viewer.page(data, clip)

    # Rebuild when any layer of this video, its calibration, or the viewer itself, changes on disk.
    stamp = tuple(p.stat().st_mtime for layer in ("bronze", "silver", "gold")
                  for p in sorted((root / layer / video_id).glob("*")) if p.is_file())  # fmt: skip
    cal_file = calibration_path(root, video_id)
    if cal_file.exists():
        stamp += (cal_file.stat().st_mtime,)
    stamp += (Path(viewer.__file__).with_name("viewer.html").stat().st_mtime,)
    st.caption("Space play/pause · ←/→ frame · Shift+←/→ 1 s · 1/2/3 mode · Esc deselect")
    st.iframe(build(video_id, stamp), height=HEIGHT)  # our own generated page, not user input


if __name__ == "__main__":
    run_app()
