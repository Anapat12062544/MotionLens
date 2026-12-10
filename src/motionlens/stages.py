"""Silver and gold stages. Each reads the previous layer's files and writes its own."""

import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
from scipy.cluster.vq import kmeans2

from motionlens import analytics, ball, calibrate, football, trajectory
from motionlens.config import Config
from motionlens.geometry import project, steady_contact
from motionlens.ingest import frames
from motionlens.schema import OBSERVATION_SCHEMA, validate

log = logging.getLogger("motionlens")


SAME_KIT = 12.0  # LAB a/b distance under which two colour clusters are one kit


def assign_groups(
    df: pl.DataFrame, appearance: pl.DataFrame, cfg: Config
) -> tuple[pl.DataFrame, dict[int, int]]:
    """group_id from k-means on each track's median jersey colour.

    Returns the frame and, for the people who are in neither team, which colour
    cluster each track fell in ({track_id: cluster}); the domain can name those
    (referee, goalkeeper). They keep a null group_id.

    ponytail: colour only. A player whose jersey is hidden lands in whichever
    cluster is nearer. Swap in a classifier model if that matters."""
    tracks = df.filter(pl.col("entity_class") == cfg.group_class).select("track_id").unique()
    colour = (
        appearance.join(tracks, on="track_id")
        .group_by("track_id")
        .agg(pl.median("l", "a", "b"), pl.len().alias("n"))
        .sort("track_id")
    )
    k = cfg.teams + cfg.other_groups
    if colour.height < k:
        return df, {}
    # Lightness counts half: it separates a dark kit from a pale one, but also
    # varies with shade and distance.
    centres, labels = kmeans2(colour.select("l", "a", "b").to_numpy() * [0.5, 1.0, 1.0], k,
                              minit="++", seed=0)  # fmt: skip
    size = np.bincount(labels, weights=colour["n"].to_numpy(), minlength=k)
    # A team has several members in view at once; an official or a goalkeeper is
    # alone. That tells a team from a big "other" cluster better than size does
    # (in a highlights reel the goalkeepers are on screen as much as anyone).
    cluster = pl.DataFrame({"track_id": colour["track_id"], "c": labels.astype(np.int64)})
    together = dict(
        analytics.trusted(df).join(cluster, on="track_id").group_by("c", "frame_id").len()
        .group_by("c").agg(pl.mean("len")).iter_rows()
    )  # fmt: skip
    teamlike = sorted((c for c in range(k) if together.get(c, 0) >= 2.5), key=lambda c: -size[c])
    merged = {c: c for c in range(k)}  # cluster -> the cluster it was folded into
    while len(teamlike) > cfg.teams:
        # One kit split in two (shade, stripes): fold together the two closest in hue.
        a, b = min(((a, b) for i, a in enumerate(teamlike) for b in teamlike[:i]),
                   key=lambda p: np.hypot(*(centres[p[0], 1:] - centres[p[1], 1:])))  # fmt: skip
        keep, drop = (a, b) if size[a] >= size[b] else (b, a)
        merged = {c: keep if m == drop else m for c, m in merged.items()}
        size[keep] += size[drop]
        teamlike.remove(drop)
    for c in np.argsort(size)[::-1]:  # too few seen together (no trusted rows yet): largest first
        if len(teamlike) < cfg.teams and int(c) not in teamlike and merged[int(c)] == int(c):
            teamlike.append(int(c))
    # A small cluster in a team's hue is that team in shade or half hidden, not an official.
    for c in range(k):
        if merged[c] == c and c not in teamlike:
            near = min(teamlike, key=lambda t: np.hypot(*(centres[c, 1:] - centres[t, 1:])))
            if np.hypot(*(centres[c, 1:] - centres[near, 1:])) < SAME_KIT:
                merged[c] = near
    labels = np.array([merged[int(c)] for c in labels])
    name = {c: f"group_{i}" for i, c in enumerate(sorted(teamlike))}
    track_ids = colour["track_id"].to_list()
    groups = pl.DataFrame({
        "track_id": track_ids,
        "g": pl.Series([name.get(int(i)) for i in labels], dtype=pl.String),
    })  # fmt: skip
    others = {t: int(c) for t, c in zip(track_ids, labels) if int(c) not in name}
    df = (
        df.drop("group_id")
        .join(groups, on="track_id", how="left")
        .rename({"g": "group_id"})
        .select(list(OBSERVATION_SCHEMA) + [c for c in trajectory.NOISE if c in df.columns])
    )
    return df, others


def markings(cal: dict, cfg: Config) -> list[np.ndarray]:
    """The domain's field markings in calibration coordinates (empty if none)."""
    if cfg.domain != "football":
        return []
    x1, y1, x2, y2 = cal.get("bounds") or football.BOUNDS
    return [m + [x1, y1] for m in football.markings(x2 - x1, y2 - y1)]


def ball_layer(cand: pl.DataFrame, table: pl.DataFrame, stride: int, cfg: Config,
               bounds: list | None, fps: float) -> pl.DataFrame:  # fmt: skip
    """The ball's image track and its ground projection (exact only while it rolls).

    Dropped first: candidates whose ground projection is off the field (spare
    balls by the touchline, the stands), and fixed white things that look like a
    ball at low resolution (penalty spots, post bases): they keep the same
    ground position for seconds while the camera moves."""
    H = dict(zip(table["frame_id"].to_list(), table["h"].to_list()))
    if cand.height:
        w = np.full((cand.height, 2), np.nan)
        for k, (f, x, y) in enumerate(cand.select("frame_id", "x", "y").iter_rows()):
            if (h := H.get(f)) is not None:
                w[k] = project(np.array(h).reshape(3, 3), [[x, y]])[0]
        keep = np.ones(cand.height, bool)
        if bounds:
            x1, y1, x2, y2 = bounds
            inside = (w[:, 0] >= x1 - 1) & (w[:, 0] <= x2 + 1) & (w[:, 1] >= y1 - 1) & (w[:, 1] <= y2 + 1)
            keep &= inside | np.isnan(w[:, 0])
        keep &= ~ball.fixed(cand["frame_id"].to_numpy(), w, fps / stride)
        cand = cand.filter(pl.Series(keep))
    b = ball.track(cand, stride)
    world = []
    for f, x, y in b.select("frame_id", "image_x", "image_y").iter_rows():
        h = H.get(f)
        world.append((None, None) if h is None else tuple(project(np.array(h).reshape(3, 3), [[x, y]])[0]))
    w = np.array(world, dtype=float).reshape(-1, 2)
    return b.with_columns(pl.Series("world_x", w[:, 0]).fill_nan(None), pl.Series("world_y", w[:, 1]).fill_nan(None))


def silver(video_id: str, calibration_path: str | Path, cfg: Config) -> Path:
    bronze = Path(cfg.out_dir) / "bronze" / video_id
    out = Path(cfg.out_dir) / "silver" / video_id
    out.mkdir(parents=True, exist_ok=True)
    run = json.loads((bronze / "run.json").read_text())
    fps, stride = run["video"]["fps"], run["config"]["stride"]
    cal = calibrate.load(calibration_path)
    obs = pl.read_parquet(bronze / "observations.parquet")
    # Bronze written before a column was added to the contract: add it, empty.
    obs = obs.with_columns(pl.lit(None, t).alias(c) for c, t in OBSERVATION_SCHEMA.items()
                           if c not in obs.columns).select(list(OBSERVATION_SCHEMA))  # fmt: skip
    motion = pl.read_parquet(bronze / "camera_motion.parquet")
    if cfg.contact == "head":
        obs = steady_contact(obs, run["video"]["height"])

    homographies = calibrate.frame_homographies(
        motion, calibrate.fit_keyframes(cal, cfg.calibration_max_rmse)
    )
    line_errors = {}
    if cfg.check_lines and (lines := markings(cal, cfg)):
        boxes = {f: g.select("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2").to_numpy()
                 for (f,), g in obs.group_by("frame_id")}  # fmt: skip
        for f, _, image in frames(run["video"]["path"], stride, run["config"]["max_frames"]):
            if (h := calibrate.nearest(homographies.get(f, (None, None)))) is not None:
                e = calibrate.line_error(h[0], *calibrate.line_map(image, boxes.get(f)), lines)
                if e is not None:
                    line_errors[f] = e

    df = calibrate.project_observations(obs, homographies, cal, cfg, line_errors)
    if cfg.teams:
        df, others = assign_groups(df, pl.read_parquet(bronze / "appearance.parquet"), cfg)
        if cfg.domain == "football":
            bounds = cal.get("bounds") or football.BOUNDS
            roles = football.roles(df, others, bounds)
            # Off the pitch beats every other reading (a camera operator behind the
            # goal is not a goalkeeper), except that officials get more room: an
            # assistant referee runs outside the touchline.
            people = df.filter(pl.col("entity_class") == cfg.group_class)
            err = cfg.max_reprojection_error
            far = set(football.bystanders(people, bounds, 3.0, max_error=err))
            near = set(football.bystanders(people, bounds, 1.0, max_error=err))
            roles |= {t: "bystander" for t in near if roles.get(t) != "referee" or t in far}
            df = df.with_columns(
                pl.col("track_id").replace_strict(roles, default=None, return_dtype=pl.String)
                .fill_null(pl.col("entity_class")).alias("entity_class")
            ).with_columns(  # a bystander in team colours is still not in the team
                pl.when(pl.col("entity_class") == "bystander").then(None)
                .otherwise(pl.col("group_id")).alias("group_id")
            )  # fmt: skip
    df = trajectory.build(df, cfg, fps, stride)
    validate(df)
    df.write_parquet(out / "observations.parquet")
    table = calibrate.calibration_table(homographies, line_errors)
    table.write_parquet(out / "calibration.parquet")
    if (bronze / "ball_candidates.parquet").exists():
        ball_layer(pl.read_parquet(bronze / "ball_candidates.parquet"), table, stride, cfg,
                   cal.get("bounds"), fps).write_parquet(out / "ball.parquet")

    ok = analytics.trusted(df)
    checked = table["line_error_px"].drop_nulls()
    summary = {
        "calibration": cal,
        "rows": df.height,
        "quality_flags": dict(df["quality_flag"].value_counts().iter_rows()),
        # Share of trusted positions that had to be filled in rather than seen.
        "missing_observation_rate": round(
            (ok["position_source"] == "interpolated").mean() or 0.0, 4
        ),
        "median_reprojection_error": ok["reprojection_error"].median(),
        "max_reprojection_error": ok["reprojection_error"].max(),
        "calibration_quality": {
            "frames": table.height,
            "frames_checked_against_lines": checked.len(),
            "line_error_px_median": checked.median(),
            "line_error_px_p90": checked.quantile(0.9),
            "frames_between_two_keyframes": int(table["two_keyframes"].sum()),
        },
        "segments": df.drop_nulls("segment_id").select("track_id", "segment_id").n_unique(),
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    log.info("silver rows=%d flags=%s missing_rate=%s line_error_px=%s out=%s", df.height,
             summary["quality_flags"], summary["missing_observation_rate"],
             summary["calibration_quality"]["line_error_px_median"], out)  # fmt: skip
    return out


def gold(video_id: str, cfg: Config) -> Path:
    root = Path(cfg.out_dir)
    out = root / "gold" / video_id
    out.mkdir(parents=True, exist_ok=True)
    run = json.loads((root / "bronze" / video_id / "run.json").read_text())
    cal = json.loads((root / "silver" / video_id / "run.json").read_text())["calibration"]
    df = pl.read_parquet(root / "silver" / video_id / "observations.parquet")
    seconds_per_row = run["config"]["stride"] / run["video"]["fps"]

    zones = dict(cal.get("zones") or {})
    tables = {
        "track_summary": analytics.track_summary(df, cfg.movement_clusters),
        "occupancy": analytics.occupancy(df, cfg.grid_cell, seconds_per_row),
        "proximity": analytics.proximity(df, cfg.proximity_radius),
        "group_shape": analytics.group_shape(df),
    }
    if cfg.domain == "football":
        x1, y1, x2, y2 = cal.get("bounds") or football.BOUNDS
        zones = football.zones(x2 - x1, y2 - y1) | zones
        tables["separation"] = football.separation(df)
        tables["formation"] = football.formation(df)
        bronze, silver_dir = root / "bronze" / video_id, root / "silver" / video_id
        if (silver_dir / "ball.parquet").exists() and (bronze / "overlay_changes.parquet").exists():
            fps = run["video"]["fps"]  # frame_id counts source frames whatever the stride
            changes = football.score_changes(pl.read_parquet(bronze / "overlay_changes.parquet"), fps)
            tables["goals"] = football.goals(pl.read_parquet(silver_dir / "ball.parquet"), df, changes,
                                             cal.get("bounds") or football.BOUNDS, fps)  # fmt: skip
    if zones:
        tables["zone_events"] = analytics.zone_events(df, zones)

    for name, table in tables.items():
        table.write_parquet(out / f"{name}.parquet")
    log.info("gold %s out=%s", {k: v.height for k, v in tables.items()}, out)
    return out
