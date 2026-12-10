# Spatial accuracy audit and refactor — 2026-12-10

Clip: `match01`, 11 s of 640×360 broadcast footage (a highlight clip, one
continuous wide shot, camera pans from the halfway line to the goal). Numbers come
from `uv run python scripts/benchmark.py match01` and the checks named below.

## Audit: root causes, most damaging first

| # | Finding | Evidence | Effect |
|---|---|---|---|
| 1 | **Calibration drifted while rows were marked trusted.** One keyframe (frame 130); its homography was carried 130 frames each way by frame-to-frame camera motion. Row error was the keyframe's own fit error (0.3 m) however far it was carried. | Pitch lines drawn through the carried homography were metres off the paint at frames 0, 60, 200 and 274. Field-line check: median 7.1 px off. | 95 % of rows `ok`, many of them several metres wrong. Root cause of the bird's-eye view looking wrong. |
| 2 | **Camera motion biased by static overlays.** Score bug and club watermark never move, so their features voted "no motion". | Chaining motion between two keyframes 130 frames apart: 25.3 px and 14.5 px off the second keyframe. Masking static pixels: 13.9 and 12.2 px. | Pan under-measured, so drift (1) built up faster. |
| 3 | **Trajectories joined across identity switches.** Smoothing ran first, the speed check afterwards; an id handed to another player 15 m away was smoothed into one path and only the few fastest rows flagged. | Simulation with a switch: 1 trajectory mixing two players; 20 connected steps above 12 m/s on match01 (max 19.3 m/s). | Phantom sprints, misleading lines in the views and in distance totals (`track_summary` also summed the jump). |
| 4 | **Velocity from noise.** Speed was the gradient of lightly smoothed positions. | Simulation: a standing player read 2.3 m/s; speed error 2.3 m/s RMS. | Speed, acceleration and direction unusable for standing or slow players. |
| 5 | **Ground contact from the noisiest edge.** Bottom-centre of the box: the bottom edge moved about twice as much frame to frame as the top edge (p90 3.2 px vs 1.5 px), from leg swing and overlap. At 0.3 m/px in depth that is ~1 m. | Box-edge second differences on match01. | Depth jitter in every raw position. |
| 6 | **Dashboard rebuilt every frame.** Playback re-ran the whole Streamlit script, seeked and decoded the video in OpenCV and rebuilt a Plotly figure, with an 80 ms sleep. | `dashboard.py` loop. | ≤ 12 fps, flicker, no real synchronisation. |

Checked and found sound: timestamps (`frame_id / fps`, constant frame rate, no
duplicated frames in the source), coordinate system (metres, x along the pitch,
y across, origin at the near-left corner), pitch size (fitting the halfway line and
the penalty area in one frame gives 36 m between them, as a 105 m pitch requires).

## What changed, in priority order

1. **Honest calibration error** (`calibrate.py`): error grows with frames carried
   from a single keyframe; between keyframes the disagreement is weighted towards
   the nearer one; every frame's homography is checked against the pitch markings
   (projected markings vs detected line pixels of the same orientation) and frames
   over 8 px are unreliable. Per-frame results in `silver/<id>/calibration.parquet`.
2. **Four more keyframes for match01** (0, 65, 200, 274), each fitted from points on
   known lines and circles, verified by overlay. Fit error 0.13–0.29 m.
3. **Static overlay mask** for camera motion (`camera.static_mask`), denser
   features, tighter RANSAC.
4. **Trajectory pipeline** (`trajectory.py`): Kalman gate → segments (identity
   switch or long gap ends one) → Kalman + RTS smoother with per-row anisotropic
   noise → interpolation only inside a segment → motion from the filter state and
   timestamps. New column `segment_id`; distances never cross segments.
5. **Ground contact** from the box top plus the track's running median height
   (`geometry.steady_contact`).
6. **Client-side viewer** (`viewer.py`, `viewer.html`) embedded in Streamlit:
   synchronised video and pitch, three modes, no reruns during playback.

Tried and dropped: locking each frame's homography onto the detected lines
(refinement rather than a check). At 360p the far lines are one pixel wide or
missing and the fit latched onto the wrong parallel line often enough to make
positions worse than keyframe interpolation.

## Before and after

Simulation (5 seeds, known truth, 20 s track with stops, 90° cuts, outliers, a
6- and a 40-frame occlusion and an identity switch):

| Metric | Before | After |
|---|---|---|
| Position RMSE | 0.32 m | **0.09 m** |
| Position p95 | 0.69 m | **0.16 m** |
| Jitter while standing | 0.31 m | **0.05 m** |
| Speed read while standing | 2.28 m/s | **0.15 m/s** |
| Speed RMSE | 2.30 m/s | **0.30 m/s** |
| Error around a 90° cut | 0.28 m | **0.12 m** |
| Trajectories joining two identities | 1 | **0** |
| Rows invented inside the 40-frame gap | 0 | 0 |

Savitzky–Golay inside the new pipeline (gate and segments, no Kalman): 0.18 m
RMSE, 1.6 m/s speed error. The gain is mostly the filter, not only the gating.

Synthetic panning clip end to end: median position error 0.029 m before and after,
p95 0.060 → 0.062 m (no regression).

Real clip `match01`:

| Metric | Before | After |
|---|---|---|
| Keyframes | 1 | 5 |
| Camera-motion drift over 130 frames (0→130 / 130→274) | 25.3 / 14.5 px | 13.9 / 12.2 px |
| Field-line check, median / p90 | 7.1 / – px | 3.5 / 5.0 px |
| Frames failing the line check (> 8 px) | not checked | 0 of 275 |
| Rows trusted | 95 % (unverified) | 82 %, median estimated error 0.3–1.5 m depending on the pan |
| Raw position jitter p90 (second difference) | 0.53 m | 0.39 m |
| Filtered jitter median / p90 | 0.041 / 0.153 m | 0.003 / 0.008 m |
| Connected steps faster than 12 m/s | 20 (max 19.3 m/s) | **0** (max 11.7 m/s) |
| Trajectory segments / tracks | – | 84 / 49 |
| Dashboard cost per frame | script rerun + 80 ms sleep + seek | **0.5 ms** in the browser |

The 3.5 px line-check median is mostly a floor, not error: at 360p distant lines
are too thin to detect. On frames with a hand-fitted keyframe it reads 2–4 px.

## Not solved

- 360p is the ceiling: one pixel is up to 0.5 m in depth on the far side. A 720p or
  1080p copy of the same clip would cut every spatial error here.
- Tracking still fragments (49 tracks for about 20 people on screen). Segments make that
  visible and harmless to the geometry, but per-player totals stay partial until
  re-identification joins fragments.
- Keyframes are still annotated by hand. Annotating along lines and circles (as
  done for the four new ones) instead of exact corners would make it quicker.
