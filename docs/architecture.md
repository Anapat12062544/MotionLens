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
   │  geometry.steady_contact()  ground contact = box top + running median height
   │  calibrate.py   keyframe fits, carried between keyframes by camera motion;
   │                 each frame checked against the field markings
   │                 → world_x/y, reprojection_error, quality_flag
   │  stages.assign_groups()  colour k-means → group_id
   │  trajectory.py  outlier gate → segments → Kalman/RTS filter → short-gap fill
   │                 → velocity, acceleration, direction (from timestamps)
   ▼
SILVER     observations (same schema, spatial + kinematic columns filled)
           calibration.parquet: per-frame homography, keyframe distance, line check
   │
   │  analytics.py   track_summary, occupancy, proximity, group_shape, zone_events
   │  football.py    formation, separation, pitch zones (soccer)
   ▼
GOLD       one Parquet per analysis
   ▼
viewer.py      precomputes one video's rows, homographies, markings → JSON
viewer.html    client-side player: <video> + two canvases, three modes
dashboard.py   Streamlit host: picks the video, embeds the viewer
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
   their distance-weighted blend; their disagreement, weighted towards the nearer
   keyframe, is the row's `reprojection_error`. Carried from one keyframe only,
   the error grows by `drift_per_frame` per frame: drift is unmeasured there, so
   it is assumed, never taken as zero.
5. Each frame's homography is checked against the field markings the domain
   provides (`football.markings`): projected markings are compared with detected
   line pixels of the same orientation. Over `max_line_error_px` the frame is
   unreliable. It is a gate, not a measure: at low resolution distant lines are
   not detected, which leaves a floor of a few pixels even on a perfect fit.
6. A row is `ok` only if the error is within `max_reprojection_error`, the nearest
   keyframe is within `max_propagate_frames`, the frame passes the line check, the
   point is inside the bounds plus margin, and the class is not airborne.
   Otherwise it is `unreliable`: kept for inspection, excluded from trajectories
   and analytics.

Camera motion masks static broadcast graphics (score bug, logo): pixels that
never change while the picture moves (`camera.static_mask`). Their features said
"no motion" and halved the measured pan; masking them cut the drift between two
keyframes 130 frames apart from 25 px to 14 px.

Line-locking the homography onto the markings every frame (refining instead of
checking) was built and dropped: at 360p it latched onto the wrong parallel line
often enough to make positions worse. See `docs/spatial-audit.md`.

It came back in a narrower role (`autokey.py`, `motionlens keyframes`): not every
frame, but every 10th, to create keyframes from one hand-annotated seed per shot,
and only accepting a lock that explains at least 80 % of the visible markings
within 3.2 px. On a 1080p clip it produced 105 keyframes from 9 seeds. It still
mislocks where little paint is in view; a wrong lock typically explains about half
the markings, which is what the 80 % rule is for.

## Trajectories

Per track: rows the calibration trusts → a constant-velocity Kalman filter gates
each position (chi-square, 99.9 %) against the prediction → an isolated miss is
rejected (flagged, raw kept); `switch_frames` misses in a row end the segment and
start a new one (the id now follows someone else); a gap over `max_gap_frames`
also ends it → each segment is filtered by Kalman + RTS smoother on its frame
grid, with each measurement's noise projected from `contact_noise_px` through the
local homography (depth is noisier than width) → frames missing inside a segment
get `interpolated` rows → velocity and direction come from the filter state,
acceleration from the filtered speed over timestamps.

Savitzky–Golay (`smoother: savgol`) and no filter (`none`) remain for comparison;
`scripts/benchmark.py` scores all three against simulated truth.

More decisions:

| Decision | Why | Cost / when to revisit |
|---|---|---|
| **Detector is a function** `(frame_id, image) → boxes, ids, classes, confidences` | Two implementations exist: YOLO, and the synthetic ground-truth one used by tests and the demo | — |
| **Camera motion from LK-tracked corners**, not a learned field model | No training data needed; works on any textured ground plane | Drifts about 0.1 px per frame on 360p broadcast footage; keyframes bound it, the line check catches gross failures |
| **Kalman + RTS smoother** (Savitzky–Golay kept as an option) | Uses each row's own noise, gates outliers, splits identity switches, gives velocity from the state; on simulated truth it cut position error 0.32 → 0.09 m and speed error 2.3 → 0.3 m/s | Constant-velocity model: `motion_noise` trades lag at sharp cuts against stillness when standing |
| **Teams by k-means on torso colour** | No model, no labels | Referees and occluded jerseys are misassigned |
| **Synthetic clip as the test fixture** | The only way to assert positional accuracy without labelled footage | It flatters every stage; see roadmap |
| **Client-side viewer inside Streamlit** (`viewer.html` in `components.html`) | Playback no longer reruns the script (the old loop slept 80 ms and redrew everything per frame); drawing both views takes about 0.5 ms per frame; Streamlit stays as the host, so no new framework | The clip and rows are inlined: fine for minutes, not a full match. Serve video with range requests and page rows by time when that matters |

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
| Spatial accuracy | error at known field points; known distances (penalty-area depth 16.5 m) after projection | project landmarks not used in the fit | no (landmarks) |
| Trajectory | missing-observation rate, interpolated share per track | `silver/run.json`, `gold/track_summary.parquet` (already recorded) | no |
| Trajectory (sanity) | share of samples above a physical speed limit | flag speeds above ~12 m/s | no |
| Performance | frames per second | `run.json`, already recorded | no |
| Performance | peak memory | `/usr/bin/time -l uv run motionlens …` | no |
