"""Synchronized perspective and bird's-eye views. Run with: motionlens dashboard

Streamlit only picks the video and hands the precomputed data to the viewer
(viewer.html). Playback, drawing and interaction run in the browser, so playing
does not re-run this script or rebuild the page.
"""

import json
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from motionlens import viewer
from motionlens.config import load

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
CONFIG = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None
HEIGHT = 880

st.set_page_config(page_title="MotionLens", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
  header[data-testid="stHeader"], footer, #MainMenu { display: none; }
  .block-container { padding: 0.6rem 1rem 0 1rem; max-width: none; }
  [data-testid="stVerticalBlock"] { gap: 0.4rem; }
</style>""", unsafe_allow_html=True)  # fmt: skip

videos = sorted(p.parent.name for p in (ROOT / "bronze").glob("*/observations.parquet"))
if not videos:
    st.error(f"No data under {ROOT}/bronze. Run `motionlens demo` or `motionlens track <video>`.")
    st.stop()

left, right = st.columns([2, 7])
video_id = left.selectbox("Video", videos, label_visibility="collapsed")


@st.cache_data(show_spinner="Preparing the viewer…")
def build(video_id: str, stamp: tuple) -> str:
    cfg = load(CONFIG)
    data = viewer.payload(ROOT, video_id, cfg)
    run = json.loads((ROOT / "bronze" / video_id / "run.json").read_text())
    clip = viewer.playable_video(run["video"]["path"], ROOT / "bronze" / video_id / "preview.mp4")
    return viewer.page(data, clip)


# Rebuild when any layer of this video, or the viewer itself, changes on disk.
stamp = tuple(p.stat().st_mtime for layer in ("bronze", "silver", "gold")
              for p in sorted((ROOT / layer / video_id).glob("*")) if p.is_file())  # fmt: skip
stamp += (Path(viewer.__file__).with_name("viewer.html").stat().st_mtime,)
right.caption("Space play/pause · ←/→ frame · Shift+←/→ 1 s · 1/2/3 mode · Esc deselect")
components.html(build(video_id, stamp), height=HEIGHT, scrolling=False)
