# MotionLens — From Pixels to Patterns

Turns video into structured spatiotemporal data: detect entities, track them, project
them onto a top-down ground plane, and analyse how they move. Football (soccer)
broadcast footage is the reference case; the core knows nothing about football.

![The dashboard playing a clip: broadcast footage on the left, player positions on the pitch on the right](docs/dashboard.gif)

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

**Step 2 — calibrate.** Pick the sport first. The calibration file stores it as
`"rules"`: `"soccer"` or `"american_football"`. A file with no `rules` entry uses
American football. After the first keyframe exists you can set or switch rules by
editing `data/calibrations/<video_id>.json`, or in the dashboard **Rules**
dropdown (that writes the same field and re-runs silver and gold). Use the
landmark table for that sport.

Pick a frame where field markings are clearly visible and annotate it.

Soccer (`--units metres`, `--bounds 0 0 105 68`):

```bash
uv run motionlens annotate clips/play01.mp4 --frame 0 --units metres --bounds 0 0 105 68
```

American football (`--units yards`, `--bounds 0 0 120 53.33`):

```bash
uv run motionlens annotate clips/play01.mp4 --frame 0 --units yards --bounds 0 0 120 53.33
```

A window opens. The title points at these landmark tables and, when the
calibration file already names `rules`, shows that sport. Click 6 or more
places you can identify, spread out and not all on one line. A click can be a
landmark (line intersection, area corner, spot, hash mark) or anywhere on a
visible line or circle. `u` undoes a click, **Enter** finishes. Then, for each
numbered click, type a landmark as `x y`, or type the number or id of the
marking that click sits on. The marking list is the active sport's lines and
circles. A landmark counts as two constraints; a line or circle click counts as
one. Need at least 8, and 6 or more clicks so the fit can be cross-checked.

Soccer landmarks, in metres, on a 105 × 68 m pitch. Origin at the near-side
corner on the low-x end. Pitches differ in size; the markings (penalty area,
goal area, centre circle) do not. If you know the real size, pass it in
`--bounds` and shift the coordinates to match.

| Landmark | x | y |
|---|---|---|
| Corners | 0 or 105 | 0 or 68 |
| Halfway line × touchlines | 52.5 | 0 and 68 |
| Centre spot | 52.5 | 34 |
| Centre circle × halfway line | 52.5 | 24.85 and 43.15 |
| Penalty-area corners | 16.5 or 88.5 | 13.84 and 54.16 |
| Penalty area × goal line | 0 or 105 | 13.84 and 54.16 |
| Goal-area corners | 5.5 or 99.5 | 24.84 and 43.16 |
| Penalty spots | 11 or 94 | 34 |
| Goalposts | 0 or 105 | 30.34 and 37.66 |

American football landmarks, in yards, on a 120 × 53.33 yd field including the
end zones. Origin at the near-side corner of the low-x end zone. Goal lines sit
10 yards in from the end lines. Hash marks sit on every yard from goal line to
goal line; click a yard line × hash mark when the sideline is out of view. Use
the NFL or college hashes that match the paint. A different field size goes in
`--bounds`; shift the coordinates to match.

| Landmark | x | y |
|---|---|---|
| End lines × sidelines | 0 or 120 | 0 or 53.33 |
| Goal lines | 10 and 110 | 0 or 53.33 |
| Yard line marked 30, low-x half | 40 | 0 or 53.33 |
| Yard line marked 30, high-x half | 80 | 0 or 53.33 |
| Midfield (marked 50) | 60 | 0 or 53.33 |
| Near sideline / far sideline | | 0 / 53.33 |
| Hash marks, NFL | yard-line x from 10 to 110 | 23.58 and 29.75 |
| Hash marks, college | yard-line x from 10 to 110 | 20 and 33.33 |
| Painted yard numbers | 20, 30, 40, 50, 60, 70, 80, 90, 100 | 12 and 41.33 |

After annotating, confirm the calibration file names the sport. Example for soccer:

```json
{
  "calibration_id": "play01",
  "video_id": "play01",
  "units": "metres",
  "rules": "soccer",
  "bounds": [0.0, 0.0, 105.0, 68.0],
  "keyframes": []
}
```

For American football use `"rules": "american_football"`, `"units": "yards"` and
`"bounds": [0.0, 0.0, 120.0, 53.33]`. Re-annotating a frame keeps the `rules`
already stored in the file.

If the camera moves, annotate more frames the same way (`--frame 150`, `--frame 300`,
…). Positions between two annotated frames are carried by measured camera motion and
cross-checked; one annotated frame every 3–5 seconds of panning is a sensible start.
Annotate again after every cut.

**Step 2b (optional) — let it add keyframes for you.** With one hand-annotated
keyframe per shot, this walks each shot by camera motion and locks the calibration
onto the painted markings every 10 frames, saving each good lock as a keyframe:

```bash
uv run motionlens --config configs/default.yaml keyframes play01
```

It needs paint in view and a sharp picture (it was built on 1080p footage; at 360p
expect few locks). Panning across a stretch with only touchlines it stops or can
latch onto the wrong line, so annotate one keyframe on each side of such a stretch
and check the result in the dashboard's **Debug** mode. Auto keyframes are marked
`"source": "auto"` in the calibration file and are rebuilt on every run; your own
are never changed.

**Step 3 — world coordinates and trajectories.**

```bash
uv run motionlens --config configs/default.yaml silver play01
```

If it says a keyframe was rejected, the clicks or typed coordinates for that frame
disagree with each other: re-annotate that frame.

How many keyframes: camera motion is measured frame to frame and drifts. On 360p
broadcast footage it drifted 12–14 px over 130 frames, so annotate a keyframe
every 2–3 seconds of panning, plus the first and last frame. Open the dashboard in
**Debug** mode to check: the pitch lines are drawn through each frame's
calibration and must sit on the painted lines. The timeline's colour strip shows
the per-frame check (teal good, amber fair, red failed).

**Step 4 — analytics.**

```bash
uv run motionlens --config configs/default.yaml gold play01
```

**Step 5 — look at it.**

```bash
uv run motionlens dashboard
```

Left: the footage with ground ellipses and ID tags. Right: the pitch from above,
to scale. Both play in sync in the browser (Space, ←/→, Shift+←/→ for 1 s). Three
modes: **Presentation** (clean), **Analysis** (select a player: speed, distance,
nearest team-mate and opponent, trails, heatmaps, team visibility), **Debug**
(boxes and confidence, pitch lines through the calibration, raw vs filtered
positions, quality flags, segments).

## What you get

```
data/
  bronze/<video_id>/  observations.parquet   one row per (frame, track)
                      camera_motion.parquet  frame-to-frame camera homography, scene ids
                      appearance.parquet     torso colour per detection
                      annotated.mp4, run.json
  calibrations/<video_id>.json               landmark keyframes and `rules`
  silver/<video_id>/  observations.parquet   + world_x/y, group_id, velocity, quality_flag
                      run.json               quality summary
  gold/<video_id>/    track_summary, occupancy, proximity, group_shape, zone_events
                      + formation, separation, goals    (domain: football)
```

Query anything with DuckDB:

```bash
uv run python -c "import duckdb; duckdb.sql(\"select track_id, group_id, round(distance,1) metres, round(max_speed,1) top_speed from 'data/gold/demo/track_summary.parquet' order by distance desc\").show()"
```

## Reading the data

- **`track_id` is temporary.** It identifies a tracked box, not a player.
- **`quality_flag`**: `ok` = trusted position; `unreliable` = a position exists but
  failed a check (far from a keyframe, outside the field, implausible speed, airborne
  ball); `uncalibrated` = no position. Analytics use `ok` rows only.
- **`position_source`**: `observed` or `interpolated`. Interpolated rows have no box.
- **`world_x/y`** are filtered (Kalman + RTS smoother); **`world_x_raw/y_raw`** are
  the direct projection, never modified.
- **`segment_id`**: one continuous stretch of a track. A tracking gap longer than
  `max_gap_frames`, or a run of positions the motion model cannot explain (the
  tracker handed the id to someone else), starts a new segment. Never draw or
  measure across segments. Short gaps inside a segment are filled with
  `interpolated` rows; long gaps are left empty.
- **`reprojection_error`**: the estimated position error in world units. Between
  two keyframes it is how much the two carried calibrations disagree, weighted
  towards the nearer one; carried from one keyframe only it grows by
  `drift_per_frame` per frame. Frames whose pitch markings miss the painted lines
  by more than `max_line_error_px` are `unreliable` whatever the estimate says.
- **`group_id`** is the team, from jersey-colour clustering (grass pixels ignored).
  People in neither team's colours have no `group_id`.
- **`entity_class`** starts as the detector's class (`person`, `sports ball`). For
  football, silver renames the people who are not outfield players: `referee`
  (assistants included), `goalkeeper`, and `bystander` (camera operators, stewards,
  the crowd: anyone whose positions are mostly off the pitch).

## Known limits

- Pretrained YOLO knows `person` and `sports ball` only. Referees and goalkeepers are
  told apart afterwards by kit colour and position, which is a heuristic: a referee
  dressed like one team, or a player caught alone in an odd light, is mislabelled.
  The ball gets its own low-threshold pass and tracker (`ball.py`, `silver/<id>/ball.parquet`);
  its bird's-eye position is a ground projection, wrong while the ball is in the air.
  Custom weights: set `weights:` to your `.pt` file.
- Goals (`gold/<id>/goals.parquet`, flagged in the dashboard) rest on two signals:
  the ball last seen going into a goal mouth, and the broadcast scoreboard
  changing. `confirmed` needs both; `score_change_only` and `possible` say which
  one is missing. The scoreboard is not read, so it says the score moved, not
  for whom. "Last touch" is the nearest player to the ball shortly before: a guess.
- Ground position is the top of the box plus the track's running median box height
  (steadier than the bottom edge, which swings with the legs): still wrong for
  diving or falling players for a few frames.
- Lens distortion is ignored.
- Team colour clustering is naive; formation lines are an estimate that counts the
  goalkeeper and reads low x to high x (attacking direction is unknown).
- The calibration check needs visible field lines; at 360p distant lines are too
  thin to find, so it gates gross failures (over 8 px) rather than measuring error.
- The dashboard inlines the clip and all rows: fine for clips of a few minutes.

## Development

```bash
uv run pytest
```

```bash
uv run ruff check
```

Design and trade-offs: [docs/architecture.md](docs/architecture.md). Status and
next steps: [docs/roadmap.md](docs/roadmap.md).
