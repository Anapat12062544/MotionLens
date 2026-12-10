"""The ball: one small, fast object, so it gets its own detector pass and tracker.

The general tracker needs a confident detection to start a track; a ball of a few
pixels rarely gives one (on a 360p clip it was found in 29 % of frames). A
separate low-threshold pass finds a candidate in most frames, plus false ones
(socks, line crossings, heads). This picks, frame by frame, the candidate the
ball's recent motion predicts, and fills only short gaps.

Its world position is the ground projection of the ball's image point: exact
while it rolls, wrong while it is in the air (it lands too far from the camera).
Nothing in a single view can tell the two apart, so it is labelled as such.
"""

import numpy as np
import polars as pl

CANDIDATES = {"frame_id": pl.Int64, "x": pl.Float32, "y": pl.Float32,
              "size": pl.Float32, "confidence": pl.Float32}  # fmt: skip


def fixed(frames: np.ndarray, world: np.ndarray, fps: float, cell: float = 0.75,
          seconds: float = 2.0, min_frames: int = 12) -> np.ndarray:  # fmt: skip
    """Mask of candidates at a ground spot that holds candidates in `min_frames`
    frames or more spread over more than `seconds`: a painted spot or a post base
    that the detector keeps taking for a ball, not the ball.

    ponytail: a ball left still for a set piece is dropped too. Keep candidates
    near the players' current positions if set pieces matter."""
    out = np.zeros(len(frames), bool)
    ok = np.isfinite(world).all(axis=1)
    if not ok.any():
        return out
    key = np.floor(world[ok] / cell).astype(int)
    f = frames[ok]
    cells: dict[tuple, list[int]] = {}
    for i, (kx, ky) in enumerate(key):
        for dx in (-1, 0, 1):  # a spot can sit on a cell border
            for dy in (-1, 0, 1):
                cells.setdefault((kx + dx, ky + dy), []).append(i)
    bad = set()
    for members in cells.values():
        fr = np.unique(f[members])
        span = (fr[-1] - fr[0]) / fps if len(fr) > 1 else 0
        if span > seconds and len(fr) >= min_frames:
            centre = np.median(world[ok][members], axis=0)
            close = np.linalg.norm(world[ok][members] - centre, axis=1) < cell
            bad.update(np.array(members)[close].tolist())
    idx = np.flatnonzero(ok)
    out[idx[list(bad)]] = True
    return out


def track(cand: pl.DataFrame, stride: int = 1, start_conf: float = 0.3,
          gate_px: float = 30.0, max_gap: int = 8) -> pl.DataFrame:  # fmt: skip
    """frame_id, image_x, image_y, source ('observed' | 'interpolated'), confidence.

    A track starts on a candidate of at least `start_conf`. Each next frame takes
    the candidate nearest the position predicted from the last two accepted
    ones, if within `gate_px` (plus `gate_px` per missed frame: a ball can be
    kicked). Lost for more than `max_gap` frames, it restarts. Gaps of up to
    `max_gap` frames inside a run are interpolated linearly in the image.
    """
    by_frame = {f: g for (f,), g in cand.group_by("frame_id")}
    frames = sorted(by_frame)
    out: list[tuple[int, float, float, float]] = []
    p = v = None
    last = None
    for f in frames:
        g = by_frame[f]
        xy = g.select("x", "y").to_numpy().astype(float)
        conf = g["confidence"].to_numpy()
        if p is not None and (f - last) / stride > max_gap:
            p = v = None
        if p is None:
            k = int(np.argmax(conf))
            if conf[k] < start_conf:
                continue
        else:
            steps = (f - last) / stride
            pred = p + (v if v is not None else 0) * steps
            d = np.linalg.norm(xy - pred, axis=1)
            k = int(np.argmin(d))
            if d[k] > gate_px * (1 + steps):
                continue
        q = xy[k]
        if p is not None:
            step = (q - p) / ((f - last) / stride)
            v = step if v is None else 0.5 * v + 0.5 * step
        p, last = q, f
        out.append((f, q[0], q[1], float(conf[k])))

    rows = []
    for i, (f, x, y, c) in enumerate(out):
        if i:
            f0, x0, y0, _ = out[i - 1]
            gap = (f - f0) // stride
            if 1 < gap <= max_gap + 1:
                for k in range(1, gap):
                    t = k / gap
                    rows.append((f0 + k * stride, x0 + t * (x - x0), y0 + t * (y - y0),
                                 "interpolated", None))  # fmt: skip
        rows.append((f, x, y, "observed", c))
    return pl.DataFrame(rows, schema={"frame_id": pl.Int64, "image_x": pl.Float64,
                                      "image_y": pl.Float64, "source": pl.String,
                                      "confidence": pl.Float64}, orient="row").sort("frame_id")  # fmt: skip
