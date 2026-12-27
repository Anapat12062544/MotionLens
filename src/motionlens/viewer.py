"""Everything the client-side viewer needs for one video, precomputed: no inference
and no Python runs while it plays. The dashboard embeds viewer.html with this
payload; playback, drawing and interaction then happen in the browser.

ponytail: the payload is inline JSON plus the clip as a data URI, fine for clips
of a few minutes. For full matches, serve the video with HTTP range requests and
page the rows by time window instead.
"""

import base64
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import polars as pl

from motionlens.config import Config

FLAGS = {"ok": 0, "unreliable": 1, "uncalibrated": 2}
NEUTRAL = "#9aa3ab"


def playable_video(path: str | Path, cache: Path) -> Path | None:
    """The clip as H.264 the browser can play: the file itself if it already is,
    else a cached ffmpeg transcode, else None (overlays still draw, on black)."""
    path = Path(path)
    if not path.exists():
        return None
    cap = cv2.VideoCapture(str(path))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="ignore")
    cap.release()
    if fourcc.lower() in ("avc1", "h264"):
        return path
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return cache
    if shutil.which("ffmpeg") is None:
        return None
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-g", "1", str(cache)], check=False)  # fmt: skip
    return cache if cache.exists() else None


def _group_colours(silver: pl.DataFrame, appearance: pl.DataFrame | None) -> dict[str, str]:
    """Each group drawn in its own kit colour (median torso colour of its tracks),
    lifted to a lightness that reads on a dark background."""
    groups = sorted(g for g in silver["group_id"].unique().to_list() if g is not None)
    fallback = ["#e06c5a", "#5aa2e0", "#d8a657", "#8fbf7f"]
    if appearance is None or appearance.height == 0:
        return {g: fallback[i % len(fallback)] for i, g in enumerate(groups)}
    members = silver.select("track_id", "group_id").unique().drop_nulls()
    lab = appearance.join(members, on="track_id").group_by("group_id").agg(pl.median("l", "a", "b"))
    out = {}
    for i, g in enumerate(groups):
        row = lab.filter(pl.col("group_id") == g)
        if row.height == 0:
            out[g] = fallback[i % len(fallback)]
            continue
        _, a, b = row.row(0)[1:]
        pixel = np.uint8([[[150, a, b]]])  # fixed lightness, the kit's hue and chroma
        bgr = cv2.cvtColor(pixel, cv2.COLOR_LAB2BGR)[0, 0].astype(float)
        hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
        hsv[1] = min(max(hsv[1], 110), 190)  # restrained but distinguishable
        hsv[2] = 225
        b_, g_, r_ = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]
        out[g] = f"#{r_:02x}{g_:02x}{b_:02x}"
    return out


def index_of_frame(frames: list[int], frame_id: int) -> int:
    """Index of the processed frame at or just before frame_id."""
    import bisect

    return max(0, bisect.bisect_right(frames, frame_id) - 1)


def payload(root: str | Path, video_id: str, cfg: Config) -> dict:
    """The viewer's data for one video. Coordinates are rounded to what they can
    carry (2 cm, 0.1 px) to keep it small."""
    from motionlens.stages import markings

    root = Path(root)
    bronze = root / "bronze" / video_id
    silver_dir = root / "silver" / video_id
    run = json.loads((bronze / "run.json").read_text())
    calibrated = (silver_dir / "observations.parquet").exists()
    obs = pl.read_parquet((silver_dir if calibrated else bronze) / "observations.parquet")
    for c in ("segment_id",):
        if c not in obs.columns:
            obs = obs.with_columns(pl.lit(None, pl.Int32).alias(c))
    silver_run = json.loads((silver_dir / "run.json").read_text()) if calibrated else {}
    cal = silver_run.get("calibration", {})
    table = (
        pl.read_parquet(silver_dir / "calibration.parquet")
        if (silver_dir / "calibration.parquet").exists()
        else None
    )
    appearance = (
        pl.read_parquet(bronze / "appearance.parquet")
        if (bronze / "appearance.parquet").exists()
        else None
    )

    frames = sorted(
        set(obs["frame_id"].to_list())
        | set(table["frame_id"].to_list() if table is not None else [])
    )
    index = {f: i for i, f in enumerate(frames)}
    obs = obs.sort("track_id", "frame_id")

    def col(name, digits=None, fill=None):
        s = obs[name]
        if s.dtype.is_float():
            s = s.fill_nan(None)
        if digits is not None:
            s = s.round(digits)
        return [fill if v is None else v for v in s.to_list()]

    rows = {
        "f": [index[f] for f in obs["frame_id"].to_list()],
        "t": col("track_id"),
        "s": col("segment_id", fill=-1),
        "x": col("world_x", 2), "y": col("world_y", 2),
        "rx": col("world_x_raw", 2), "ry": col("world_y_raw", 2),
        "ix": col("image_x", 1), "iy": col("image_y", 1),
        "b1": col("bbox_x1", 1), "b2": col("bbox_y1", 1), "b3": col("bbox_x2", 1), "b4": col("bbox_y2", 1),
        "c": col("detection_confidence", 2),
        "v": col("velocity", 2), "a": col("acceleration", 2), "d": col("movement_direction", 1),
        "e": col("reprojection_error", 2),
        "q": [FLAGS.get(q, 2) for q in obs["quality_flag"].to_list()],
        "o": [0 if p == "observed" else 1 for p in obs["position_source"].to_list()],
    }  # fmt: skip
    tracks = {
        int(t): {"g": g, "k": k}
        for t, g, k in obs.select("track_id", "group_id", "entity_class")
        .unique("track_id")
        .iter_rows()
    }
    summary = root / "gold" / video_id / "track_summary.parquet"
    if summary.exists():
        for r in pl.read_parquet(summary).iter_rows(named=True):
            if int(r["track_id"]) in tracks:
                tracks[int(r["track_id"])] |= {
                    "dist": round(r["distance"] or 0, 1), "vmax": round(r["max_speed"] or 0, 2),
                    "vmean": round(r["mean_speed"] or 0, 2), "dur": round(r["duration_s"] or 0, 2),
                }  # fmt: skip

    per_frame = {"h": [None] * len(frames), "le": [None] * len(frames), "kd": [None] * len(frames)}
    if table is not None:
        for r in table.iter_rows(named=True):
            i = index[r["frame_id"]]
            per_frame["h"][i] = r["h"] and [round(v, 9) for v in r["h"]]
            per_frame["le"][i] = (
                None if r["line_error_px"] is None else round(r["line_error_px"], 2)
            )
            per_frame["kd"][i] = r["frames_from_keyframe"]
    keyframes = {}
    for k in cal.get("keyframes", []):
        if k["frame_id"] not in index:
            continue
        pts = list(k.get("image_points") or [])
        pts += [a["image_point"] for a in k.get("line_annotations") or []]
        pts += [a["image_point"] for a in k.get("circle_annotations") or []]
        keyframes[index[k["frame_id"]]] = pts

    ball = [None] * len(frames)
    if (silver_dir / "ball.parquet").exists():
        for f, ix, iy, src, x, y in pl.read_parquet(silver_dir / "ball.parquet").select(
            "frame_id", "image_x", "image_y", "source", "world_x", "world_y"
        ).iter_rows():
            if f in index:
                r2 = (lambda v: None if v is None else round(v, 2))
                ball[index[f]] = [round(ix, 1), round(iy, 1), r2(x), r2(y), int(src != "observed")]

    goals = []
    gpath = root / "gold" / video_id / "goals.parquet"
    if gpath.exists():
        for g in pl.read_parquet(gpath).iter_rows(named=True):
            goals.append({
                "f": index_of_frame(frames, g["frame_id"]),
                "sf": None if g["score_change_frame"] is None else index_of_frame(frames, g["score_change_frame"]),
                "end": g["goal_end"], "status": g["status"], "why": g["evidence"],
                "bx": g["ball_x"], "by": g["ball_y"],
                "touch": g["last_touch_track_id"], "team": g["last_touch_group_id"],
            })  # fmt: skip

    bounds = cal.get("bounds") or None
    lines = [np.round(m, 2).tolist() for m in markings(cal)] if bounds else []
    labels, zones, decorations = [], {}, None
    if bounds:
        from motionlens.registry import for_calibration

        sport = for_calibration(cal)
        x1, y1, x2, y2 = bounds
        length, width = x2 - x1, y2 - y1
        labels = [
            {"text": lab["text"], "x": round(lab["x"] + x1, 2), "y": round(lab["y"] + y1, 2)}
            for lab in sport.labels(length, width)
        ]
        zones = {
            name: [round(box[0] + x1, 2), round(box[1] + y1, 2),
                   round(box[2] + x1, 2), round(box[3] + y1, 2)]
            for name, box in sport.zones(length, width).items()
        }
        decorations = sport.decorations()
    return {
        "video_id": video_id,
        "fps": run["video"]["fps"], "width": run["video"]["width"], "height": run["video"]["height"],
        "frames": frames, "calibrated": calibrated, "units": cal.get("units", "units"),
        "bounds": bounds, "markings": lines, "labels": labels, "zones": zones,
        "decorations": decorations, "keyframes": keyframes,
        "max_line_error_px": cfg.max_line_error_px,
        "groups": _group_colours(obs, appearance), "neutral": NEUTRAL,
        "tracks": tracks, "rows": rows, "frame": per_frame, "ball": ball, "goals": goals,
    }  # fmt: skip


def page(data: dict, video: Path | None) -> str:
    """viewer.html with the payload and the clip inlined."""
    html = Path(__file__).with_name("viewer.html").read_text()
    src = ""
    if video is not None:
        src = "data:video/mp4;base64," + base64.b64encode(video.read_bytes()).decode()
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return html.replace("/*__DATA__*/null", blob).replace("__VIDEO_SRC__", src)
