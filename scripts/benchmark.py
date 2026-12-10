"""Reproducible trajectory and calibration benchmark. Run: uv run python scripts/benchmark.py

1. Simulated trajectories with known truth: starts, stops, a sharp turn, anisotropic
   noise like broadcast footage (depth noisier than width), outliers, a short and a
   long dropout and an identity switch. Scores the silver trajectory stage.
2. The synthetic panning clip end to end (positions against ground truth).
3. A real clip, if its silver output exists: jitter, implausible steps, flags.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from motionlens import trajectory
from motionlens.config import Config
from motionlens.schema import OBSERVATION_SCHEMA

FPS = 25.0


def simulate(seed: int = 0):
    """(truth (n, 2), observed rows) for one 20 s track with a switch to another player."""
    rng = np.random.default_rng(seed)
    n = int(20 * FPS)
    t = np.arange(n) / FPS
    # speed profile: stand 2 s, accelerate to 7 m/s, cruise, decelerate, stand 3 s, jog
    v = np.interp(t, [0, 2, 3.5, 8, 9.5, 12.5, 13, 20], [0, 0, 7, 7, 0, 0, 3, 3])
    heading = np.where(t < 6, 0.0, np.pi / 2)  # 90 degree cut at 6 s
    heading = np.where(t > 14, np.pi, heading)  # and back the other way
    pos = np.cumsum(np.c_[np.cos(heading), np.sin(heading)] * v[:, None] / FPS, axis=0)
    truth = pos + [30.0, 20.0]
    noisy = truth + rng.normal(0, [0.08, 0.35], truth.shape)  # x: across image, y: depth
    out = rng.random(n) < 0.02
    noisy[out] += rng.normal(0, 3.0, (out.sum(), 2))  # box glitches / partial occlusion
    keep = np.ones(n, bool)
    keep[100:106] = False  # short occlusion (6 frames)
    keep[300:340] = False  # long occlusion (40 frames): must not be bridged
    switch = 420  # tracker hands the id to a player 15 m away from here on
    truth_id = np.where(np.arange(n) >= switch, 1, 0)
    other = truth + [0.0, 15.0]
    noisy[switch:] = other[switch:] + rng.normal(0, [0.08, 0.35], (n - switch, 2))
    f = np.flatnonzero(keep)
    rows = {c: [None] * len(f) for c in OBSERVATION_SCHEMA}
    rows |= {
        "video_id": ["sim"] * len(f), "scene_id": [0] * len(f), "frame_id": f,
        "timestamp_ms": f * 1000 / FPS, "track_id": [1] * len(f), "entity_class": ["person"] * len(f),
        "world_x": noisy[f, 0], "world_y": noisy[f, 1],
        "world_x_raw": noisy[f, 0], "world_y_raw": noisy[f, 1],
        "position_source": ["observed"] * len(f), "quality_flag": ["ok"] * len(f),
    }  # fmt: skip
    df = pl.DataFrame({k: v for k, v in rows.items() if k in OBSERVATION_SCHEMA},
                      schema=OBSERVATION_SCHEMA, strict=False)  # fmt: skip
    if hasattr(trajectory, "NOISE"):  # the silver stage hands over each row's noise
        df = df.with_columns(_r_xx=pl.lit(0.08**2), _r_xy=pl.lit(0.0), _r_yy=pl.lit(0.35**2))
    true_pos = np.where(truth_id[:, None] == 1, other, truth)
    return true_pos, v, truth_id, df


def score_simulation(cfg: Config) -> dict:
    res = []
    for seed in range(5):
        truth, speed, truth_id, df = simulate(seed)
        out = trajectory.build(df, cfg, FPS).sort("frame_id")
        ok = out.filter(pl.col("quality_flag") == "ok")
        f = ok["frame_id"].to_numpy()
        err = np.linalg.norm(ok.select("world_x", "world_y").to_numpy() - truth[f], axis=1)
        raw = out.filter(pl.col("position_source") == "observed").drop_nulls("world_x_raw")
        fr = raw["frame_id"].to_numpy()
        raw_err = np.linalg.norm(
            raw.select("world_x_raw", "world_y_raw").to_numpy() - truth[fr], axis=1
        )
        stand = (f >= 10) & (f < 45)  # standing still, 0.4-1.8 s
        sp = ok["velocity"].to_numpy().astype(float)
        cut = (f >= 140) & (f < 160)  # +-0.4 s around the 90 degree cut at 6 s
        # A trajectory is wrong where it joins the two identities or spans the long gap.
        seg = ok["segment_id"].to_numpy() if "segment_id" in ok.columns else None
        if seg is None:  # old output: a trajectory only broke at gaps over max_gap_frames
            seg = np.cumsum(np.r_[0, np.diff(f) > cfg.max_gap_frames])
        mixed = sum(len(set(truth_id[f[seg == s]])) > 1 for s in np.unique(seg))
        bridged = int(((f > 300) & (f < 340)).sum())  # rows invented inside the long gap
        res.append({
            "rmse_m": float(np.sqrt(np.mean(err**2))),
            "raw_rmse_m": float(np.sqrt(np.mean(raw_err**2))),
            "p95_m": float(np.percentile(err, 95)),
            "standing_jitter_m": float(np.std(ok.select("world_x", "world_y").to_numpy()[stand], axis=0).sum()),
            "standing_speed_ms": float(np.nanmean(sp[stand])),
            "turn_error_m": float(np.sqrt(np.mean(err[cut] ** 2))),
            "speed_rmse_ms": float(np.sqrt(np.nanmean((sp - speed[f]) ** 2))),
            "max_speed_ms": float(np.nanmax(sp)),
            "segments_mixing_identities": int(mixed),
            "rows_invented_in_long_gap": bridged,
            "rows_kept_share": float(ok.height / df.height),
        })  # fmt: skip
    return {k: round(float(np.mean([r[k] for r in res])), 3) for k in res[0]}


def score_demo() -> dict:
    from motionlens import stages, track
    from motionlens.synthetic import make_demo

    with tempfile.TemporaryDirectory() as d:
        video, calibration, detect, truth = make_demo(d, size=(960, 540), n_frames=120, fps=30.0)
        cfg = Config(out_dir=d, domain="football")
        track.run(video, cfg, detect)
        stages.silver("demo", calibration, cfg)
        s = pl.read_parquet(Path(d) / "silver" / "demo" / "observations.parquet")
    ok = s.filter(pl.col("quality_flag") == "ok")
    exp = truth[ok["frame_id"].to_numpy(), ok["track_id"].to_numpy() - 1]
    err = np.linalg.norm(ok.select("world_x", "world_y").to_numpy() - exp, axis=1)
    return {"median_m": round(float(np.median(err)), 3), "p95_m": round(float(np.percentile(err, 95)), 3),
            "trusted_share": round(ok.height / s.height, 3)}  # fmt: skip


def score_real(video_id: str, root: str = "data") -> dict | None:
    p = Path(root) / "silver" / video_id / "observations.parquet"
    if not p.exists():
        return None
    s = pl.read_parquet(p)
    fps = json.loads((Path(root) / "bronze" / video_id / "run.json").read_text())["video"]["fps"]
    ok = s.filter(pl.col("quality_flag") == "ok").sort("track_id", "frame_id")
    seg = "segment_id" if "segment_id" in ok.columns else "track_id"

    def d2(x, y):
        v = ok.with_columns(
            pl.col("frame_id").diff(2).over(seg).alias("g"),
            ((pl.col(x).diff().diff().over(seg)) ** 2 + (pl.col(y).diff().diff().over(seg)) ** 2).sqrt().alias("j"),
        ).filter(pl.col("g") == 2)["j"].drop_nulls()  # fmt: skip
        return round(float(v.median()), 3), round(float(v.quantile(0.9)), 3)

    st = ok.with_columns(
        pl.col("frame_id").diff().over(seg).alias("g"),
        ((pl.col("world_x").diff().over(seg)) ** 2 + (pl.col("world_y").diff().over(seg)) ** 2).sqrt().alias("d"),
    ).filter(pl.col("g") == 1)  # fmt: skip
    speed = st["d"] * fps
    run = json.loads((Path(root) / "silver" / video_id / "run.json").read_text())
    return {
        "raw_jitter_median_p90_m": d2("world_x_raw", "world_y_raw"),
        "filtered_jitter_median_p90_m": d2("world_x", "world_y"),
        "connected_steps_over_12ms": int((speed > 12).sum()),
        "max_connected_step_speed_ms": round(float(speed.max()), 1),
        "flags": dict(s["quality_flag"].value_counts().iter_rows()),
        "calibration": run.get("calibration_quality"),
    }


if __name__ == "__main__":
    cfg = Config()
    report = {"simulation": score_simulation(cfg), "synthetic_clip": score_demo(),
              "real": {v: score_real(v) for v in sys.argv[1:] or ["match01"]}}  # fmt: skip
    print(json.dumps(report, indent=2))
