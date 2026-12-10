# MotionLens architecture

## What it does

```
video file
   │  ingest.frames()                 (frame_id, timestamp_ms, image)
   ▼
track.py   detect + track             boxes, class, confidence, track_id
           camera.interframe()        frame-to-frame camera homography, scene cuts
           torso colour               for team grouping
   ▼
BRONZE     observations · camera_motion · appearance
   │
   │  calibrate.py   keyframe fits, carried between keyframes by camera motion
   │                 → world_x/y, reprojection_error, quality_flag
   │  stages.assign_groups()  colour k-means → group_id
   │  trajectory.py  gap filling, smoothing, velocity, acceleration, direction
   ▼
SILVER     observations (same schema, spatial + kinematic columns filled)
   │
   │  analytics.py   track_summary, occupancy, proximity, group_shape, zone_events
   │  football.py    snap, formation, routes, separation
   ▼
GOLD       one Parquet per analysis
   ▼
dashboard.py   perspective view + bird's-eye view at one frame
```

Each stage reads the previous stage's Parquet and writes its own. Stages do not
call each other; the files are the interface. That gives reproducibility (re-run
any stage from stored inputs) and makes each stage testable with a small DataFrame.

## Data contract

One table, one schema: [`schema.py`](../src/motionlens/schema.py). One row is one
entity in one frame. All 23 columns from the spec are present from bronze onward,
plus `world_x_raw`/`world_y_raw` (the position before smoothing);
columns a layer has not computed are **null**.

Rules enforced by `validate()` before anything is written:

- required columns are non-null; boxes have positive area; confidence is in [0, 1]
- observed rows have a box; interpolated rows have a world position and no box
- `(video_id, frame_id, track_id)` is unique
- `position_source` ∈ `observed | interpolated`
- `quality_flag` ∈ `ok | uncalibrated | unreliable`
- `ok` requires world coordinates; world coordinates require a `calibration_id`

The last rule is the "no misleading coordinates" requirement made mechanical: a
position cannot be marked good unless it can be traced to a calibration.

Layout on disk: `data/<layer>/<video_id>/…`, queried with DuckDB globs
(`data/silver/*/observations.parquet`).

## Decisions and trade-offs

| Decision | Why | Cost / when to revisit |
|---|---|---|
| **One schema for bronze and silver**, nulls for uncomputed columns | One contract, one validator, no bronze→silver mapping code | Bronze files carry empty columns (Parquet stores all-null columns in a few bytes) |
| **Detection and tracking are one stage** | Ultralytics runs both in `model.track()`; splitting them would mean re-implementing its tracker glue. Swapping weights or tracker is a config change | Detections that never join a track are not stored. If detection precision/recall must be measured separately, add a `detections.parquet` written from `model.predict()` |
| **Our own frame loop feeds the model**, rather than handing Ultralytics the file | We own `frame_id`, timestamps and sampling, so every downstream row is tied to a source frame | Slightly slower than Ultralytics' batched reader |
| **Ingestion is a generator function**, not a class hierarchy | A stream source is another generator yielding the same tuple; no interface is needed until there are two sources | None yet |
| **Timestamps = frame_id / fps** | Deterministic and exact for constant-frame-rate files | Wrong for variable-frame-rate video; switch to container timestamps if such a file appears |
| **Geometry in plain functions on NumPy arrays**, world units unspecified | Works for a pitch, a shop floor or a road; unit is set by the landmark file | Callers must keep track of units; stored in the calibration file |
| **Flat dataclass config from YAML** | Typos fail at load; no config framework | Nested per-stage config when stages multiply |
| **ByteTrack default, BoT-SORT optional** | ByteTrack is faster and has no extra model; BoT-SORT adds camera-motion compensation, which helps on panning broadcast shots | Evaluate both on real footage in Phase 1 follow-up |
| **`yolo11n` default at `imgsz=1280`** | Runs on CPU/MPS; larger input matters more than a larger model for small players | Move to `s`/`m` or custom weights once throughput is measured |
| **Football logic lives in its own module** (`football.py`) | Core stays reusable | — |
| **stdlib `logging`, key=value messages** | Enough for a local batch tool | Switch to JSON logs if runs are ever aggregated |

## How dynamic calibration works

1. Bronze measures, for each processed frame, the homography from the previous
   image to this one, using corner features tracked on the background (entity boxes
   masked out, RANSAC). If frames cannot be related, a new `scene_id` starts.
2. Each annotated keyframe gives an image→world homography. A keyframe is rejected
   if its landmark fit or its leave-one-out error exceeds `calibration_max_rmse`.
3. Each keyframe's homography is carried forward and backward through the measured
   camera motion, never across a scene change.
4. A frame between two keyframes gets both carried homographies. The position is
   their distance-weighted blend; their disagreement is the row's
   `reprojection_error`. That is a per-row error estimate that needs no ground truth.
5. A row is `ok` only if the error is within `max_reprojection_error`, the nearest
   keyframe is within `max_propagate_frames`, the point is inside the bounds plus
   margin, and the class is not airborne. Otherwise it is `unreliable`: the
   coordinate is kept for inspection but excluded from trajectories and analytics.

More decisions:

| Decision | Why | Cost / when to revisit |
|---|---|---|
| **Detector is a function** `(frame_id, image) → boxes, ids, classes, confidences` | Two implementations exist: YOLO, and the synthetic ground-truth one used by tests and the demo | — |
| **Camera motion from LK-tracked corners**, not a learned field model | No training data needed; works on any textured ground plane | Drifts over long pans and is fooled by large static overlays; keyframes bound the drift |
| **Savitzky–Golay smoothing** | One SciPy call, no motion model to tune | A Kalman filter would handle uneven sampling and uncertainty better |
| **Teams by k-means on torso colour** | No model, no labels | Referees and occluded jerseys are misassigned |
| **Synthetic clip as the test fixture** | The only way to assert positional accuracy without labelled footage | It flatters every stage; see roadmap |
| **Streamlit reruns the script per frame** for playback | Simplest synchronised two-view player | ~10 fps playback; pre-render if smoother video is needed |

## Evaluation criteria

On the synthetic clip, position error and speed error are asserted in
`tests/test_pipeline.py`. Nothing has been measured on real footage. Metrics that
need ground truth are blocked until a clip is annotated; none will be reported before that.

| Area | Metric | How | Needs ground truth |
|---|---|---|---|
| Detection | precision, recall, mAP@0.5 | `model.val()` on an annotated frame sample | yes (boxes) |
| Tracking | ID switches, IDF1, HOTA | TrackEval on a MOT-format annotated clip | yes (boxes + IDs) |
| Tracking (proxy) | tracks per clip vs. entities on screen, median track length | DuckDB over bronze | no |
| Calibration | reprojection RMSE (world units) | `fit_homography` over inliers, plus error on held-out landmarks | no (landmarks) |
| Spatial accuracy | error at known field points; yard-line spacing after projection | project landmarks not used in the fit | no (landmarks) |
| Trajectory | missing-observation rate, interpolated share per track | `silver/run.json`, `gold/track_summary.parquet` (already recorded) | no |
| Trajectory (sanity) | share of samples above a physical speed limit | flag speeds above ~11 yd/s (≈ 10 m/s) | no |
| Performance | frames per second | `run.json`, already recorded | no |
| Performance | peak memory | `/usr/bin/time -l uv run motionlens …` | no |
