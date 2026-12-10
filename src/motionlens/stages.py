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


def assign_groups(df: pl.DataFrame, appearance: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """group_id from k-means on each track's median torso colour.

    ponytail: colour only. Referees, and players whose jersey is hidden, land in
    whichever cluster is nearer. Swap in a classifier model if that matters."""
    tracks = df.filter(pl.col("entity_class") == cfg.group_class).select("track_id").unique()
    colour = (
        appearance.join(tracks, on="track_id")
        .group_by("track_id")
        .agg(pl.median("l", "a", "b"))
        .sort("track_id")
    )
    if colour.height < cfg.teams + cfg.other_groups:
        return df
    k = cfg.teams + cfg.other_groups
    # Hue only (a, b): lightness varies with shade and distance more than between kits.
    _, labels = kmeans2(colour.select("a", "b").to_numpy(), k, minit="++", seed=0)
    # The `teams` clusters with the most observations are the teams; the rest
    # (referee, goalkeepers, stewards) keep a null group_id.
    size = np.bincount(
        labels, weights=colour.join(appearance.group_by("track_id").len(), on="track_id",
                                    maintain_order="left")["len"].to_numpy(), minlength=k,
    )  # fmt: skip
    name = {int(c): f"group_{i}" for i, c in enumerate(sorted(np.argsort(size)[::-1][: cfg.teams]))}
    groups = colour.select(
        "track_id", pl.Series("g", [name.get(int(i)) for i in labels], pl.String)
    )
    return (
        df.drop("group_id")
        .join(groups, on="track_id", how="left")
        .rename({"g": "group_id"})
        .select(list(OBSERVATION_SCHEMA) + [c for c in trajectory.NOISE if c in df.columns])
    )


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
        df = assign_groups(df, pl.read_parquet(bronze / "appearance.parquet"), cfg)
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
