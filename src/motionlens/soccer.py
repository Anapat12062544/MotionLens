"""Association football (soccer), as a sport implementation.

Coordinates: metres. x runs 0-105 along the pitch (goal lines at 0 and 105),
y runs 0-68 across it. Real pitches vary (100-110 x 64-75 m): a clip's own size
goes in its calibration `bounds`; the constants here are the common default.
"""

import numpy as np
import polars as pl

from motionlens.analytics import trusted
from motionlens.geometry import line_coefficients
from motionlens.sport import GoldInputs, Sport

BOUNDS = [0.0, 0.0, 105.0, 68.0]


def zones(length: float = 105.0, width: float = 68.0) -> dict[str, list[float]]:
    """Analysis zones as [x1, y1, x2, y2] for a pitch of the given size."""
    y1, y2 = width / 2 - 20.16, width / 2 + 20.16
    third = length / 3
    return {
        "penalty_area_low_x": [0.0, y1, 16.5, y2],
        "penalty_area_high_x": [length - 16.5, y1, length, y2],
        "third_low_x": [0.0, 0.0, third, width],
        "third_middle": [third, 0.0, 2 * third, width],
        "third_high_x": [2 * third, 0.0, length, width],
    }


ZONES = zones()


def _line_mark(mark_id: str, label: str, p1, p2) -> dict:
    return {"id": mark_id, "kind": "line", "label": label,
            "line": line_coefficients(p1, p2).tolist()}  # fmt: skip


def annotation_markings(length: float = 105.0, width: float = 68.0) -> list[dict]:
    """Lines and circles a click can be assigned to, origin at the low corner."""
    L, W, cy = length, width, width / 2
    y_pen = (cy - 20.16, cy + 20.16)
    y_goal = (cy - 9.16, cy + 9.16)
    marks = [
        _line_mark("touchline_low_y", "touchline, low y", (0.0, 0.0), (L, 0.0)),
        _line_mark("touchline_high_y", "touchline, high y", (0.0, W), (L, W)),
        _line_mark("goal_line_low_x", "goal line, low x", (0.0, 0.0), (0.0, W)),
        _line_mark("goal_line_high_x", "goal line, high x", (L, 0.0), (L, W)),
        _line_mark("halfway", "halfway line", (L / 2, 0.0), (L / 2, W)),
        _line_mark("penalty_area_low_x_front", "penalty area front, low x",
                   (16.5, y_pen[0]), (16.5, y_pen[1])),
        _line_mark("penalty_area_low_x_low_y", "penalty area, low x, low y",
                   (0.0, y_pen[0]), (16.5, y_pen[0])),
        _line_mark("penalty_area_low_x_high_y", "penalty area, low x, high y",
                   (0.0, y_pen[1]), (16.5, y_pen[1])),
        _line_mark("penalty_area_high_x_front", "penalty area front, high x",
                   (L - 16.5, y_pen[0]), (L - 16.5, y_pen[1])),
        _line_mark("penalty_area_high_x_low_y", "penalty area, high x, low y",
                   (L - 16.5, y_pen[0]), (L, y_pen[0])),
        _line_mark("penalty_area_high_x_high_y", "penalty area, high x, high y",
                   (L - 16.5, y_pen[1]), (L, y_pen[1])),
        _line_mark("goal_area_low_x_front", "goal area front, low x",
                   (5.5, y_goal[0]), (5.5, y_goal[1])),
        _line_mark("goal_area_low_x_low_y", "goal area, low x, low y",
                   (0.0, y_goal[0]), (5.5, y_goal[0])),
        _line_mark("goal_area_low_x_high_y", "goal area, low x, high y",
                   (0.0, y_goal[1]), (5.5, y_goal[1])),
        _line_mark("goal_area_high_x_front", "goal area front, high x",
                   (L - 5.5, y_goal[0]), (L - 5.5, y_goal[1])),
        _line_mark("goal_area_high_x_low_y", "goal area, high x, low y",
                   (L - 5.5, y_goal[0]), (L, y_goal[0])),
        _line_mark("goal_area_high_x_high_y", "goal area, high x, high y",
                   (L - 5.5, y_goal[1]), (L, y_goal[1])),
        {"id": "centre_circle", "kind": "circle", "label": "centre circle",
         "center": [L / 2, cy], "radius": 9.15},
        {"id": "penalty_arc_low_x", "kind": "circle", "label": "penalty arc, low x",
         "center": [11.0, cy], "radius": 9.15},
        {"id": "penalty_arc_high_x", "kind": "circle", "label": "penalty arc, high x",
         "center": [L - 11.0, cy], "radius": 9.15},
    ]
    return marks


def markings(length: float = 105.0, width: float = 68.0, step: float = 0.25) -> list[np.ndarray]:
    """Pitch markings as world polylines (each (n, 2), points every `step` metres).

    Fixed IFAB distances, measured from the goal lines and the centre of the
    width, so a pitch of any length and width draws correctly. Used both to draw
    the bird's-eye view and to lock the calibration onto the visible lines."""
    L, W, cy = length, width, width / 2

    def seg(a, b):
        n = max(int(np.hypot(b[0] - a[0], b[1] - a[1]) / step), 1) + 1
        return np.linspace(a, b, n)

    def arc(cx, cyy, r, t0=0.0, t1=2 * np.pi):
        t = np.linspace(t0, t1, max(int(r * abs(t1 - t0) / step), 8) + 1)
        return np.c_[cx + r * np.cos(t), cyy + r * np.sin(t)]

    def rect(x0, y0, x1, y1):
        return [seg((x0, y0), (x1, y0)), seg((x1, y0), (x1, y1)), seg((x1, y1), (x0, y1))]

    out = [seg((0, 0), (L, 0)), seg((L, 0), (L, W)), seg((L, W), (0, W)), seg((0, W), (0, 0)),
           seg((L / 2, 0), (L / 2, W)), arc(L / 2, cy, 9.15)]  # fmt: skip
    # The penalty arc ("D") is the part of the 9.15 m circle round the spot outside the area.
    t = np.arccos(5.5 / 9.15)
    for gx, d in ((0.0, 1.0), (L, -1.0)):  # goal line x, direction into the pitch
        out += rect(gx, cy - 20.16, gx + d * 16.5, cy + 20.16)
        out += rect(gx, cy - 9.16, gx + d * 5.5, cy + 9.16)
        out.append(arc(gx + d * 11, cy, 9.15, -t, t) if d > 0 else arc(gx - 11, cy, 9.15, np.pi - t, np.pi + t))
    return out


def formation(df: pl.DataFrame, lines: int = 3) -> pl.DataFrame:
    """One row per track: mean position relative to its team's centroid, the line
    it plays in (0 = lowest x) and the team's shape, e.g. "4-3-3".

    ponytail: lines are cut at the largest gaps in mean depth. The shape reads
    from low x to high x because attacking direction is unknown; the goalkeeper
    and any referee clustered into the team are counted; a player whose track
    broke counts once per fragment. Needs identity (re-id) to do better."""
    team = ["video_id", "group_id"]
    frame = ["video_id", "frame_id", "group_id"]
    players = (
        trusted(df)
        .drop_nulls("group_id")
        .with_columns(
            (pl.col("world_x") - pl.mean("world_x").over(frame)).alias("depth"),
            (pl.col("world_y") - pl.mean("world_y").over(frame)).alias("width"),
        )
        .group_by(*team, "track_id")
        .agg(pl.mean("depth"), pl.mean("width"), pl.len().alias("frames"))
        # ponytail: drops short fragments (under a fifth of the team's longest track)
        # so one player is not counted many times. Stitching fragments needs re-id.
        .filter(pl.col("frames") >= 0.2 * pl.max("frames").over(team))
        .sort(*team, "depth")
    )
    parts = []
    for _, t in players.group_by(team, maintain_order=True):
        line = np.zeros(t.height, dtype=np.int32)
        if t.height > lines:
            cuts = np.sort(np.argsort(np.diff(t["depth"].to_numpy()))[-(lines - 1) :])
            line = np.searchsorted(cuts, np.arange(t.height), side="left").astype(np.int32)
        shape = "-".join(str(n) for n in np.bincount(line))
        parts.append(t.with_columns(pl.Series("line", line), pl.lit(shape).alias("shape")))
    if not parts:
        return players.with_columns(
            pl.lit(None, pl.Int32).alias("line"), pl.lit(None, pl.String).alias("shape")
        )
    return pl.concat(parts)


def separation(df: pl.DataFrame) -> pl.DataFrame:
    """Distance from each player to the nearest player of another group, per frame."""
    a = (
        trusted(df)
        .drop_nulls("group_id")
        .select("video_id", "frame_id", "track_id", "group_id", "world_x", "world_y")
    )
    return (
        a.join(a, on=["video_id", "frame_id"], suffix="_b")
        .filter(pl.col("group_id") != pl.col("group_id_b"))
        .with_columns(
            (
                (pl.col("world_x") - pl.col("world_x_b")) ** 2
                + (pl.col("world_y") - pl.col("world_y_b")) ** 2
            )
            .sqrt()
            .alias("separation")
        )
        .sort("separation")
        .group_by("video_id", "frame_id", "track_id", "group_id", maintain_order=True)
        .agg(pl.first("track_id_b").alias("nearest_opponent"), pl.first("separation"))
        .sort("frame_id", "track_id")
    )


def roles(df: pl.DataFrame, clusters: dict[int, int], bounds: list,
          min_rows: int = 25) -> dict[int, str]:  # fmt: skip
    """Name the people who wear neither team's colours: {track_id: role}.

    Decided per colour cluster, from where its trusted positions are:
    - mostly within 9 m of a goal line, in front of the goal: "goalkeeper";
    - otherwise, mostly on the pitch: "referee" (assistants share the kit and
      run the touchline, so they come along);
    - mostly off the pitch (stewards, photographers) or hardly seen: no role.
    ponytail: position only. A referee filmed mainly at corners reads as a
    goalkeeper; a kit classifier would not care."""
    x1, y1, x2, y2 = bounds
    cy = (y1 + y2) / 2
    # Deep in front of a goal, not merely in the penalty area: in highlights the
    # referee spends most of the clip in the area too.
    in_box = ((pl.col("world_x") - x1 <= 9.0) | (x2 - pl.col("world_x") <= 9.0)) & (
        (pl.col("world_y") - cy).abs() <= 12.0
    )
    on_pitch = pl.col("world_x").is_between(x1, x2) & pl.col("world_y").is_between(y1, y2)
    cluster = pl.DataFrame({"track_id": list(clusters), "cluster": list(clusters.values())},
                           schema={"track_id": pl.Int64, "cluster": pl.Int64})  # fmt: skip
    stats = (
        trusted(df).join(cluster, on="track_id").group_by("cluster")
        .agg(pl.len().alias("n"), (in_box & on_pitch).mean().alias("box"), on_pitch.mean().alias("pitch"))
    )  # fmt: skip
    role = {}
    for c, n, box, pitch in stats.iter_rows():
        if n >= min_rows and pitch >= 0.5:
            role[c] = "goalkeeper" if box > 0.5 else "referee"
    return {t: role[c] for t, c in clusters.items() if c in role}


def bystanders(df: pl.DataFrame, bounds: list, outside_m: float = 1.0, share: float = 0.7,
               min_rows: int = 10, max_error: float | None = None) -> list[int]:  # fmt: skip
    """Tracks of people who are not taking part: camera operators, stewards,
    photographers, the crowd, substitutes warming up. Their positions are mostly
    more than `outside_m` beyond the pitch lines. A player who steps off for a
    throw-in or a corner spends most of the track on the pitch and is kept.

    Counts every position the calibration can vouch for (error within
    `max_error`), not only trusted rows: someone far outside the pitch is flagged
    unreliable for exactly that reason, and must still be counted here."""
    x1, y1, x2, y2 = bounds
    off = ~(pl.col("world_x").is_between(x1 - outside_m, x2 + outside_m)
            & pl.col("world_y").is_between(y1 - outside_m, y2 + outside_m))  # fmt: skip
    placed = df.drop_nulls("world_x")
    if max_error is not None:
        placed = placed.filter(pl.col("reprojection_error") <= max_error)
    stats = placed.group_by("track_id").agg(pl.len().alias("n"), off.mean().alias("off"))
    return stats.filter((pl.col("n") >= min_rows) & (pl.col("off") >= share))["track_id"].to_list()


GOALS_SCHEMA = {
    "frame_id": pl.Int64, "score_change_frame": pl.Int64, "goal_end": pl.String,
    "status": pl.String, "evidence": pl.String, "ball_x": pl.Float64, "ball_y": pl.Float64,
    "last_touch_track_id": pl.Int64, "last_touch_group_id": pl.String,
}  # fmt: skip


def score_changes(overlay: pl.DataFrame, fps: float, min_pixels: int = 6) -> list[int]:
    """Frames where the scoreboard changed and stayed changed.

    The scoreboard is the widest broadcast graphic (at least twice as wide as
    tall; a club logo is not). A run of frames over `min_pixels` strongly changed
    pixels is one change, at its peak. ponytail: no digit reading, so a change is
    "the score moved", not which team's number; OCR the graphic if that matters."""
    boards = overlay.filter(pl.col("w") >= 2 * pl.col("h"))
    if boards.height == 0:
        return []
    region = boards.sort("w", descending=True)["region"][0]
    r = overlay.filter((pl.col("region") == region) & (pl.col("strong_pixels") >= min_pixels)).sort("frame_id")
    out, run = [], []
    for f, n in r.select("frame_id", "strong_pixels").iter_rows():
        if run and f - run[-1][0] > fps:  # a new change, a second or more later
            out.append(max(run, key=lambda x: x[1])[0])
            run = []
        run.append((f, n))
    if run:
        out.append(max(run, key=lambda x: x[1])[0])
    return out


def goals(ball: pl.DataFrame, obs: pl.DataFrame, changes: list[int], bounds: list, fps: float,
          lookback_s: float = 20.0, near_m: float = 6.0, post_margin: float = 1.0) -> pl.DataFrame:  # fmt: skip
    """Goals from two independent signals, each row saying which it rests on.

    - the ball last seen heading into a goal mouth (within `near_m` of the middle
      of a goal line and moving towards it), or beyond the line between the posts;
    - the scoreboard changing (`score_changes`).
    `confirmed`: both, the ball approach within `lookback_s` before the change.
    `score_change_only`: the score moved but the ball was not seen going in.
    `possible`: the ball was seen beyond the line between the posts, no score
    change (highlight clips often cut before the graphic updates).
    `post_margin`: how far outside a post the ball's ground position may be and
    still count as between the posts. The ball is in the air or in the net by then,
    so its ground projection is off by up to a metre.
    The goal moment is the ball's last frame going in; last touch is the nearest
    player within 1.5 m of the ball during the 3 s before it (a guess, labelled so).
    """
    x1, y1, x2, y2 = bounds
    cy, half = (y1 + y2) / 2, 7.32 / 2
    seen = ball.filter(pl.col("source") == "observed").drop_nulls("world_x").sort("frame_id")
    f = seen["frame_id"].to_numpy()
    xy = seen.select("world_x", "world_y").to_numpy()

    def approach(i: int):
        """(goal end, why) if ball observation i is going into a goal, else None."""
        for gx, end, d in ((x2, "high_x", 1), (x1, "low_x", -1)):
            beyond = (xy[i, 0] - gx) * d > 0 and abs(xy[i, 1] - cy) <= half + post_margin
            if beyond:
                return end, "ball beyond the goal line between the posts"
            near = np.hypot(xy[i, 0] - gx, xy[i, 1] - cy) <= near_m
            prev = np.flatnonzero((f < f[i]) & (f >= f[i] - 5))
            moving_in = len(prev) and (xy[i, 0] - xy[prev[0], 0]) * d > 0.3
            if near and moving_in:
                return end, "ball last seen moving into the goal mouth"
        return None

    def last_touch(frame: int):
        trusted = obs.filter((pl.col("quality_flag") == "ok") & ~pl.col("entity_class").is_in(["referee", "bystander"]))
        for i in np.flatnonzero((f <= frame) & (f >= frame - 3 * fps))[::-1]:
            near = trusted.filter(pl.col("frame_id") == f[i]).with_columns(
                ((pl.col("world_x") - xy[i, 0]) ** 2 + (pl.col("world_y") - xy[i, 1]) ** 2).sqrt().alias("d")
            ).filter(pl.col("d") <= 1.5).sort("d")
            if near.height:
                return near["track_id"][0], near["group_id"][0]
        return None, None

    rows, used = [], set()
    for s in changes:
        hits = [(i, a) for i in np.flatnonzero((f <= s) & (f >= s - lookback_s * fps)) if (a := approach(i))]
        if hits:
            i, (end, why) = hits[-1]
            used.update(j for j, _ in hits)
            rows.append((int(f[i]), s, end, "confirmed", f"{why}; scoreboard changed {(s - f[i]) / fps:.1f} s later",
                         float(xy[i, 0]), float(xy[i, 1]), *last_touch(int(f[i]))))  # fmt: skip
        else:
            rows.append((s, s, None, "score_change_only", "scoreboard changed; ball not seen going in",
                         None, None, None, None))  # fmt: skip
    for i in range(len(f)):
        a = approach(i)
        if a and a[1].startswith("ball beyond") and i not in used and not any(abs(r[0] - f[i]) < 3 * fps for r in rows):
            rows.append((int(f[i]), None, a[0], "possible", a[1] + "; no scoreboard change seen",
                         float(xy[i, 0]), float(xy[i, 1]), *last_touch(int(f[i]))))  # fmt: skip
    return pl.DataFrame(rows, schema=GOALS_SCHEMA, orient="row").sort("frame_id")


def apply_labels(df: pl.DataFrame, clusters: dict[int, int], bounds: list[float],
                 group_class: str, max_error: float | None) -> pl.DataFrame:  # fmt: skip
    """Rename people who wear neither team's colours, and drop bystanders from teams.

    Off the pitch beats every other reading (a camera operator behind the goal is
    not a goalkeeper), except that officials get more room: an assistant referee
    runs outside the touchline."""
    named = roles(df, clusters, bounds)
    people = df.filter(pl.col("entity_class") == group_class)
    far = set(bystanders(people, bounds, 3.0, max_error=max_error))
    near = set(bystanders(people, bounds, 1.0, max_error=max_error))
    named |= {t: "bystander" for t in near if named.get(t) != "referee" or t in far}
    return df.with_columns(
        pl.col("track_id").replace_strict(named, default=None, return_dtype=pl.String)
        .fill_null(pl.col("entity_class")).alias("entity_class")
    ).with_columns(  # a bystander in team colours is still not in the team
        pl.when(pl.col("entity_class") == "bystander").then(None)
        .otherwise(pl.col("group_id")).alias("group_id")
    )  # fmt: skip


class Soccer(Sport):
    key = "soccer"
    display_name = "Soccer"
    units = "metres"
    bounds = BOUNDS

    def markings(self, length: float, width: float) -> list[np.ndarray]:
        return markings(length, width)

    def annotation_markings(self, length: float, width: float) -> list[dict]:
        return annotation_markings(length, width)

    def decorations(self) -> dict:
        """Corner arcs, goal frames and spots the pitch markings do not include."""
        return {"corner_arc": 1.0, "goal_width": 7.32, "goal_depth": 2.0, "spots": True}

    def zones(self, length: float, width: float) -> dict[str, list[float]]:
        return zones(length, width)

    def label_others(
        self, df: pl.DataFrame, clusters: dict[int, int], bounds: list[float],
        group_class: str, max_error: float | None,
    ) -> pl.DataFrame:  # fmt: skip
        return apply_labels(df, clusters, bounds, group_class, max_error)

    def analyses(self, df: pl.DataFrame, inputs: GoldInputs) -> dict[str, pl.DataFrame]:
        return {"separation": separation(df), "formation": formation(df)}

    def events(self, df: pl.DataFrame, inputs: GoldInputs) -> dict[str, pl.DataFrame]:
        ball_path = inputs.silver / "ball.parquet"
        overlay = inputs.bronze / "overlay_changes.parquet"
        if not (ball_path.exists() and overlay.exists()):
            return {}
        changes = score_changes(pl.read_parquet(overlay), inputs.fps)
        return {"goals": goals(pl.read_parquet(ball_path), df, changes, inputs.bounds, inputs.fps)}


implementation = Soccer()
