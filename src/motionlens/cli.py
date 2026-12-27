import argparse
import logging
import subprocess
import sys
from pathlib import Path

from motionlens.config import load


def main() -> None:
    parser = argparse.ArgumentParser(prog="motionlens")
    parser.add_argument("--config", default=None, help="YAML file, see configs/default.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("track", help="video -> bronze observations")
    p.add_argument("video")

    p = sub.add_parser(
        "annotate",
        help="click landmarks, lines or circles on a frame -> calibration keyframe",
        description=(
            "Click landmarks on one video frame. A click can be a landmark (then type "
            "its field position) or anywhere on a visible line or circle (then pick "
            "that marking from the active sport's list). Use the landmark table in the "
            "README for the sport named by the calibration file's rules entry. A file "
            "with no rules entry uses the fallback sport. Pass --units and --bounds "
            "from that same table. A landmark counts as two constraints; a line or "
            "circle click counts as one. Need at least 8."
        ),
    )
    p.add_argument("video")
    p.add_argument("--frame", type=int, required=True)
    p.add_argument("--calibration", help="default: <out_dir>/calibrations/<video_id>.json")
    p.add_argument("--units", default=None, help="world units; see the README landmark tables")
    p.add_argument(
        "--bounds", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
        help="field bounds; see the README landmark tables",
    )

    p = sub.add_parser("keyframes", help="hand keyframes -> more keyframes, locked onto the markings")
    p.add_argument("video_id")
    p.add_argument("--calibration", help="default: <out_dir>/calibrations/<video_id>.json")
    p.add_argument("--step", type=int, default=10, help="frames between locks")

    p = sub.add_parser("silver", help="bronze + calibration -> world coordinates, trajectories")
    p.add_argument("video_id")
    p.add_argument("--calibration", help="default: <out_dir>/calibrations/<video_id>.json")

    p = sub.add_parser("gold", help="silver -> analytics tables")
    p.add_argument("video_id")

    sub.add_parser("dashboard", help="open the dashboard")
    sub.add_parser("demo", help="run every stage on a synthetic clip (no model needed)")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = load(args.config)
    root = Path(cfg.out_dir)

    if args.command == "track":
        from motionlens import track

        track.run(args.video, cfg)
    elif args.command == "annotate":
        from motionlens.annotate import annotate

        video_id = Path(args.video).stem
        annotate(args.video, args.frame,
                 args.calibration or root / "calibrations" / f"{video_id}.json",
                 args.units, args.bounds)  # fmt: skip
    elif args.command == "keyframes":
        from motionlens import autokey, calibrate, stages

        path = args.calibration or root / "calibrations" / f"{args.video_id}.json"
        added = autokey.run(args.video_id, path, root, stages.markings(calibrate.load(path)),
                            args.step)  # fmt: skip
        print(f"{len(added)} auto keyframes added to {path}. Check them in the dashboard's "
              "Debug mode before trusting the result.")
    elif args.command == "silver":
        from motionlens import stages

        stages.silver(args.video_id,
                      args.calibration or root / "calibrations" / f"{args.video_id}.json", cfg)  # fmt: skip
    elif args.command == "gold":
        from motionlens import stages

        stages.gold(args.video_id, cfg)
    elif args.command == "dashboard":
        app = Path(__file__).with_name("dashboard.py")
        theme = ["--theme.base=dark", "--theme.backgroundColor=#141619",
                 "--theme.secondaryBackgroundColor=#1b1e22", "--theme.primaryColor=#e2b45a",
                 "--browser.gatherUsageStats=false"]  # fmt: skip
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), *theme, "--",
                        str(root), args.config or ""], check=False)  # fmt: skip
    elif args.command == "demo":
        from motionlens import stages, track
        from motionlens.synthetic import make_demo

        video, calibration, detect, _ = make_demo(root / "demo")
        track.run(video, cfg, detect)
        stages.silver("demo", calibration, cfg)
        stages.gold("demo", cfg)
        print("Demo data written. Now run: uv run motionlens dashboard")


if __name__ == "__main__":
    main()
