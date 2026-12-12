"""Render one clip as a vertical MP4 (1080 x 1350, the 4:5 feed format): the footage
with tracked players on top, the pitch from above underneath, in sync.

    uv run python scripts/export_video.py match01

Writes data/exports/<video_id>_4x5.mp4 (H.264, yuv420p, no audio). Needs ffmpeg.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from PIL import Image, ImageDraw, ImageFont

from motionlens import viewer
from motionlens.ingest import frames
from motionlens.registry import PITCH_RULES, get

W, H = 1080, 1350
BG, TEXT, MUTED, ACCENT = "#141619", "#d5dae0", "#8b949d", "#e2b45a"
VIDEO_Y, PITCH_X, PITCH_W = 122, 120, 840
UNSURE_M = 3.0  # positions flagged unreliable are still shown, hollow, up to this estimated error
TRAIL_S = 2.0
MARGIN = 36
HIDDEN = ("bystander", "sports ball")


def bgr(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def font(size: int, bold: bool = False):
    for path, index in (("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0),
                        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0)):  # fmt: skip
        try:
            return ImageFont.truetype(path, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default()


def main(video_id: str, root: Path = Path("data")) -> Path:
    run = json.loads((root / "bronze" / video_id / "run.json").read_text())
    fps, vw, vh = run["video"]["fps"], run["video"]["width"], run["video"]["height"]
    obs = pl.read_parquet(root / "silver" / video_id / "observations.parquet")
    obs = obs.filter(~pl.col("entity_class").is_in(HIDDEN))
    colours = viewer._group_colours(obs, pl.read_parquet(root / "bronze" / video_id / "appearance.parquet"))
    colour_of = {t: bgr(colours.get(g, viewer.NEUTRAL))
                 for t, g in obs.select("track_id", "group_id").unique("track_id").iter_rows()}  # fmt: skip
    in_team = dict(obs.select("track_id", pl.col("group_id").is_not_null()).unique("track_id").iter_rows())
    by_frame = {f: g for (f,), g in obs.group_by("frame_id")}
    ok = obs.filter((pl.col("quality_flag") == "ok") & pl.col("world_x").is_not_null())
    paths = {k: g.sort("frame_id").select("frame_id", "world_x", "world_y").to_numpy()
             for k, g in ok.group_by("track_id", "segment_id")}  # fmt: skip
    ball_path = root / "silver" / video_id / "ball.parquet"
    ball = ({r["frame_id"]: r for r in pl.read_parquet(ball_path).iter_rows(named=True)}
            if ball_path.exists() else {})  # fmt: skip
    goals_path = root / "gold" / video_id / "goals.parquet"
    goals = pl.read_parquet(goals_path)["frame_id"].to_list() if goals_path.exists() else []

    sv = W / vw  # video scale
    video_h = round(vh * sv)
    s = PITCH_W / 105.0  # pitch scale, px per metre
    pitch_y = VIDEO_Y + video_h + 58
    pitch_h = round(68 * s)

    def to_pitch(xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.c_[PITCH_X + xy[:, 0] * s, pitch_y + (68 - xy[:, 1]) * s]

    # Everything that does not change: background, titles, the empty pitch.
    base = np.full((H, W, 3), bgr(BG), np.uint8)
    cv2.rectangle(base, (PITCH_X - 14, pitch_y - 14), (PITCH_X + PITCH_W + 14, pitch_y + pitch_h + 14),
                  bgr("#1a2320"), -1)  # fmt: skip
    for i in range(0, 105, 10):  # mowing stripes
        if (i // 10) % 2 == 0:
            a, b = to_pitch([[i, 68], [min(i + 10, 105), 0]]).astype(int)
            cv2.rectangle(base, tuple(a), tuple(b), bgr("#1d2824"), -1)
    for line in get(PITCH_RULES).markings(105.0, 68.0):
        cv2.polylines(base, [to_pitch(line).astype(np.int32)], False, (150, 162, 156), 2, cv2.LINE_AA)
    img = Image.fromarray(base[..., ::-1].copy())
    d = ImageDraw.Draw(img)
    d.text((MARGIN, 24), "MotionLens", font=font(46, True), fill=TEXT)
    d.text((MARGIN + 2, 80), "One broadcast camera in, player positions on the pitch out",
           font=font(23), fill=MUTED)  # fmt: skip
    d.text((MARGIN, pitch_y - 44), "FROM ABOVE, TO SCALE", font=font(19, True), fill=MUTED)
    d.text((W - MARGIN, pitch_y - 44), "solid: trusted     ring: less certain (est. error over 1.5 m)",
           font=font(19), fill=MUTED, anchor="ra")  # fmt: skip
    base = np.asarray(img)[..., ::-1].copy()
    f_id, f_time, f_goal = font(17, True), font(24, True), font(26, True)

    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for frame_id, _, image in frames(run["video"]["path"]):
        out = base.copy()
        out[VIDEO_Y : VIDEO_Y + video_h] = cv2.resize(image, (W, video_h), interpolation=cv2.INTER_CUBIC)
        labels = []  # (x, y, text, fill, background) drawn with PIL afterwards
        rows = by_frame.get(frame_id)
        if rows is not None:
            for r in rows.drop_nulls("bbox_x1").iter_rows(named=True):
                c = colour_of[r["track_id"]]
                bw = (r["bbox_x2"] - r["bbox_x1"]) * sv
                foot = (int(r["image_x"] * sv), int(VIDEO_Y + r["image_y"] * sv))
                cv2.ellipse(out, foot, (max(int(bw * 0.6), 8), max(int(bw * 0.2), 3)), 0, 0, 360, c, 3, cv2.LINE_AA)
                if in_team[r["track_id"]]:
                    labels.append((int((r["bbox_x1"] + r["bbox_x2"]) / 2 * sv),
                                   int(VIDEO_Y + r["bbox_y1"] * sv) - 14, str(r["track_id"]), "#f2f4f6", "#16191c"))  # fmt: skip
        b = ball.get(frame_id)
        if b is not None and b["image_x"] is not None:
            cv2.circle(out, (int(b["image_x"] * sv), int(VIDEO_Y + b["image_y"] * sv)), 9, (110, 227, 255), 2, cv2.LINE_AA)

        # Bird's-eye: trails, then dots.
        for (track, _), p in paths.items():
            recent = p[(p[:, 0] <= frame_id) & (p[:, 0] >= frame_id - TRAIL_S * fps)]
            if len(recent) >= 2:
                cv2.polylines(out, [to_pitch(recent[:, 1:]).astype(np.int32)], False,
                              tuple(int(v * 0.6) for v in colour_of[track]), 3, cv2.LINE_AA)  # fmt: skip
        if rows is not None:
            for r in rows.drop_nulls("world_x").iter_rows(named=True):
                sure = r["quality_flag"] == "ok"
                on_pitch = -2 <= r["world_x"] <= 107 and -2 <= r["world_y"] <= 70
                if not sure and not (on_pitch and (r["reprojection_error"] or 99) <= UNSURE_M):
                    continue
                x, y = to_pitch([[r["world_x"], r["world_y"]]])[0].astype(int)
                team, c = in_team[r["track_id"]], colour_of[r["track_id"]]
                radius = 15 if team else 9
                if sure:
                    cv2.circle(out, (x, y), radius, c, -1, cv2.LINE_AA)
                    cv2.circle(out, (x, y), radius, (19, 17, 15), 2, cv2.LINE_AA)
                else:
                    cv2.circle(out, (x, y), radius, bgr("#1a2320"), -1, cv2.LINE_AA)
                    cv2.circle(out, (x, y), radius, c, 2, cv2.LINE_AA)
                if team:
                    labels.append((x, y, str(r["track_id"]), "#0f1113" if sure else "#c8ced4", None))
        if b is not None and b["world_x"] is not None and 0 <= b["world_x"] <= 105 and 0 <= b["world_y"] <= 68:
            x, y = to_pitch([[b["world_x"], b["world_y"]]])[0].astype(int)
            cv2.circle(out, (x, y), 6, (238, 241, 241), -1, cv2.LINE_AA)

        img = Image.fromarray(out[..., ::-1])
        d = ImageDraw.Draw(img)
        for x, y, text, fill, background in labels:
            if background:
                box = d.textbbox((x, y), text, font=f_id, anchor="mm")
                d.rectangle((box[0] - 5, box[1] - 3, box[2] + 5, box[3] + 3), fill=background)
            d.text((x, y), text, font=f_id, fill=fill, anchor="mm")
        seconds = frame_id / fps
        d.text((W - MARGIN, 48), f"{int(seconds // 60)}:{seconds % 60:04.1f}", font=f_time, fill=MUTED, anchor="rm")
        scored = [g for g in goals if g <= frame_id]
        if scored:
            box = d.textbbox((W - MARGIN - 16, 92), "GOAL", font=f_goal, anchor="rm")
            d.rounded_rectangle((box[0] - 16, box[1] - 9, box[2] + 16, box[3] + 9), 8, fill=ACCENT)
            d.text((W - MARGIN - 16, 92), "GOAL", font=f_goal, fill="#141619", anchor="rm")
        writer.write(np.asarray(img)[..., ::-1])
    writer.release()

    out_path = root / "exports" / f"{video_id}_4x5.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-an", "-c:v", "libx264", "-preset", "slow",
                    "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)], check=True)  # fmt: skip
    return out_path


if __name__ == "__main__":
    print(main(sys.argv[1]))
