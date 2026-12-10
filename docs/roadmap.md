# Roadmap

"Built" means the code exists and passes tests on the synthetic clip
(`motionlens demo`), where ground truth is known. "Validated" means measured on real
footage. Nothing is validated yet.

| Phase | Built | Validated on real footage |
|---|---|---|
| 0 Foundation: uv, config, schema, tests | ✅ | n/a |
| 1 Detection + tracking (YOLO, ByteTrack/BoT-SORT) | ✅ | ❌ |
| 2 Manual calibration, homography, projection | ✅ | ❌ |
| 3 Trajectories: gaps, smoothing, speed, direction | ✅ | ❌ |
| 4 Dynamic calibration: camera motion, scene cuts, quality flags | ✅ | ❌ |
| 5 Dashboard: synchronized views, playback, selection | ✅ | ❌ |
| 6 Analytics: core + football (soccer) module | ✅ | ❌ |

Synthetic-clip results (150 frames, camera pans 20 m and zooms 15 %, two keyframes):
median position error 0.02 m, worst 0.10 m. Real footage will be worse: the
synthetic field is flat, sharply textured, has no lens distortion, and the "detector"
is perfect.

## Next: validate on real footage

1. **Run one real clip through all five steps** in the README. Note where it breaks.
2. **Tracking quality.** Watch `annotated.mp4`. Compare `tracker: bytetrack.yaml`
   against `botsort.yaml`. Count tracks vs players on screen (fragmentation proxy).
3. **Calibration quality.** Annotate one extra frame mid-pan but leave it out of the
   calibration file; compare its landmarks' projected positions with their true ones.
   That is the honest spatial-accuracy number.
4. **Decide on custom weights.** If referees or the ball matter, label ~200 frames
   (player / referee / ball) and fine-tune; point `weights:` at the result.
5. **Ground truth for tracking metrics.** Annotate one clip in MOT format, then
   compute IDF1/HOTA with TrackEval. Until then only proxies are reported.
6. **Use public ground truth before annotating anything.** SoccerNet-GSR (200
   broadcast clips with pitch positions, team, jersey number) scores positions per
   frame. For tactics, one World Cup 2022 match: FIFA+ replay as video, PFF FC
   tracking and StatsBomb events as the answer key. Access and licences unchecked.

## Later, if the real-footage run shows the need

- Automatic field-line / keypoint detection to replace manual keyframes
- Mask static broadcast graphics before estimating camera motion
- Team classifier model instead of colour clustering; referee class
- Chunked Parquet writes for full games
- Lens-distortion correction
- Ball tracking in the air (needs more than a ground-plane homography)
- Perspective-view trails drawn from world history (needs per-frame H stored in silver)
