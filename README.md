# MotionLens — From Pixels to Patterns

Turns video into structured spatiotemporal data: detect entities, track them, project
them onto a top-down ground plane, and analyse how they move. American football
broadcast footage is the reference case; the core knows nothing about football.

**Status.** Every stage runs end to end and is tested against a synthetic clip with
known ground truth (panning, zooming camera). It has **not** been validated on real
broadcast footage yet, so no accuracy on real video is claimed.

## 1. Install

Needs [uv](https://docs.astral.sh/uv/). From the project folder:

```bash
uv sync
```

## 2. See it work (no footage or model needed)

```bash
uv run motionlens demo
```

```bash
uv run motionlens dashboard
```

The first command renders a synthetic clip and runs every stage on it. The second
opens the dashboard in your browser: pick `demo`, press **Play**.

## 3. Run it on your own clip

Use a short clip (10–30 s) to start. Put it anywhere, e.g. `clips/play01.mp4`. The
file name without extension becomes the `video_id` (`play01`).

**Step 1 — detect and track.** Downloads the YOLO weights on first run.

```bash
uv run motionlens --config configs/default.yaml track clips/play01.mp4
```

Open `data/bronze/play01/annotated.mp4` and check that players keep their IDs.

**Step 2 — calibrate.** Pick a frame where field markings are clearly visible and
annotate it:

```bash
uv run motionlens annotate clips/play01.mp4 --frame 0 --units yards --bounds 0 0 120 53.33
```

A window opens. Click 6 or more landmarks you can place on the field (yard line ×
sideline, yard line × hash mark), spread out and not all on one line. `u` undoes a
click, **Enter** finishes. Then type each point's field position in the terminal as
`x y`:

| Landmark | x | y |
|---|---|---|
| Goal lines | 10 and 110 | |
| A yard line marked "30" on the low-x half | 40 | |
| A yard line marked "30" on the high-x half | 80 | |
| Near sideline / far sideline | | 0 / 53.33 |
| Hash marks, NFL | | 23.58 and 29.75 |
| Hash marks, college | | 20 and 33.33 |

If the camera moves, annotate more frames the same way (`--frame 150`, `--frame 300`,
…). Positions between two annotated frames are carried by measured camera motion and
cross-checked; one annotated frame every 3–5 seconds of panning is a sensible start.
Annotate again after every cut.

**Step 3 — world coordinates and trajectories.**

```bash
uv run motionlens --config configs/default.yaml silver play01
```

If it says a keyframe was rejected, the clicks or typed coordinates for that frame
disagree with each other: re-annotate that frame.

**Step 4 — analytics.**

```bash
uv run motionlens --config configs/default.yaml gold play01
```

**Step 5 — look at it.**

```bash
uv run motionlens dashboard
```

## What you get

```
data/
  bronze/<video_id>/  observations.parquet   one row per (frame, track)
                      camera_motion.parquet  frame-to-frame camera homography, scene ids
                      appearance.parquet     torso colour per detection
                      annotated.mp4, run.json
  calibrations/<video_id>.json               your landmark keyframes
  silver/<video_id>/  observations.parquet   + world_x/y, group_id, velocity, quality_flag
                      run.json               quality summary
  gold/<video_id>/    track_summary, occupancy, proximity, group_shape, zone_events
                      + formation, routes, separation   (domain: football)
```

Query anything with DuckDB:

```bash
uv run python -c "import duckdb; duckdb.sql(\"select track_id, group_id, round(distance,1) yards, round(max_speed,1) top_speed from 'data/gold/demo/track_summary.parquet' order by distance desc\").show()"
```

## Reading the data

- **`track_id` is temporary.** It identifies a tracked box, not a player.
- **`quality_flag`**: `ok` = trusted position; `unreliable` = a position exists but
  failed a check (far from a keyframe, outside the field, implausible speed, airborne
  ball); `uncalibrated` = no position. Analytics use `ok` rows only.
- **`position_source`**: `observed` or `interpolated`. Interpolated rows have no box.
- **`world_x/y`** are smoothed; **`world_x_raw/y_raw`** are the direct projection.
- **`reprojection_error`**: between two keyframes it is how much the two disagree
  about that position; with one keyframe it is that keyframe's landmark fit error.
- **`group_id`** comes from jersey-colour clustering. Referees land in a team.

## Known limits

- Pretrained YOLO knows `person` and `sports ball` only. Referees are `person`; a
  football is rarely found. Custom weights: set `weights:` to your `.pt` file.
- Ground position is the bottom centre of the box: wrong for diving or half-hidden players.
- Lens distortion is ignored.
- Team colour clustering is naive; snap and line-of-scrimmage are estimates.
- In the dashboard's perspective view, trails are past image positions; with a
  moving camera they include the camera's motion. The bird's-eye trails do not.

## Development

```bash
uv run pytest
```

```bash
uv run ruff check
```

Design and trade-offs: [docs/architecture.md](docs/architecture.md). Status and
next steps: [docs/roadmap.md](docs/roadmap.md).
