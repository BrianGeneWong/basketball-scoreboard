"""Save still frames for labeling (to fine-tune the detector on your own footage).

Takes frames densely around each labeled make (where the ball and rim matter most) plus random
frames from the rest of the game, so the model also learns what *isn't* a ball.

  .venv/bin/python extract_frames.py footage/game1.mp4 --random 150
"""
import argparse
import random
import sys
from pathlib import Path

import cv2

from common import default_labels_path, load_labels, output_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--labels")
    ap.add_argument("--before", type=float, default=1.5)
    ap.add_argument("--after", type=float, default=0.5)
    ap.add_argument("--step", type=float, default=0.25, help="seconds between frames near makes")
    ap.add_argument("--random", type=int, default=100, help="extra random frames from the whole game")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()

    video = Path(args.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Could not open {video}")
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)

    labels_path = Path(args.labels) if args.labels else default_labels_path(video)
    labels = load_labels(labels_path) if labels_path.exists() else []
    times = set()
    for lab in labels:
        t = lab["t"] - args.before
        while t <= lab["t"] + args.after:
            if 0 <= t < duration:
                times.add(round(t, 2))
            t += args.step
    rng = random.Random(args.seed)
    times |= {round(rng.uniform(0, duration), 2) for _ in range(args.random)}

    out = output_dir(video, args.out) / "frames"
    out.mkdir(parents=True, exist_ok=True)
    saved = 0
    for t in sorted(times):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, img = cap.read()
        if ok:
            cv2.imwrite(str(out / f"{video.stem}_{t:08.2f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
    print(f"Saved {saved} frames to {out} ({len(labels)} labeled makes, {args.random} random)")


if __name__ == "__main__":
    main()
