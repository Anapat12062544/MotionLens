"""Silver and gold stages. Each reads the previous layer's files and writes its own."""

import json
import logging
from pathlib import Path

import polars as pl
from scipy.cluster.vq import kmeans2

from motionlens import analytics, calibrate, football, trajectory
from motionlens.config import Config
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
    if colour.height < cfg.teams:
        return df
    _, labels = kmeans2(colour.select("l", "a", "b").to_numpy(), cfg.teams, minit="++", seed=0)
    groups = colour.select("track_id", pl.Series("g", [f"group_{i}" for i in labels]))
    return (
        df.drop("group_id")
        .join(groups, on="track_id", how="left")
        .rename({"g": "group_id"})
        .select(list(OBSERVATION_SCHEMA))
    )


def silver(video_id: str, calibration_path: str | Path, cfg: Config) -> Path:
    bronze = Path(cfg.out_dir) / "bronze" / video_id
    out = Path(cfg.out_dir) / "silver" / video_id
    out.mkdir(parents=True, exist_ok=True)
    run = json.loads((bronze / "run.json").read_text())
    fps, stride = run["video"]["fps"], run["config"]["stride"]
    cal = calibrate.load(calibration_path)

    df = calibrate.project_observations(
        pl.read_parquet(bronze / "observations.parquet"),
        pl.read_parquet(bronze / "camera_motion.parquet"),
        cal,
        cfg,
    )
    if cfg.teams:
        df = assign_groups(df, pl.read_parquet(bronze / "appearance.parquet"), cfg)
    df = trajectory.build(df, cfg, fps, stride)
    validate(df)
    df.write_parquet(out / "observations.parquet")

    ok = analytics.trusted(df)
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
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    log.info("silver rows=%d flags=%s missing_rate=%s out=%s", df.height,
             summary["quality_flags"], summary["missing_observation_rate"], out)  # fmt: skip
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
        zones = football.ZONES | zones
        tables["separation"] = football.separation(df)
        snap = football.snap_frame(df)
        if snap is None:
            log.warning("no snap found: formation and routes skipped")
        else:
            tables["formation"] = football.formation(df, snap)
            tables["routes"] = football.routes(df, snap)
    if zones:
        tables["zone_events"] = analytics.zone_events(df, zones)

    for name, table in tables.items():
        table.write_parquet(out / f"{name}.parquet")
    log.info("gold %s out=%s", {k: v.height for k, v in tables.items()}, out)
    return out
