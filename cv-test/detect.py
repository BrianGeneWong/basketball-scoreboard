"""Run ball + rim detection over a game video, cache per-frame detections, and flag made baskets.

Examples
  # Quick check: only process a few seconds around each labeled make (needs footage/game1.csv)
  .venv/bin/python detect.py footage/game1.mp4

  # Whole game (needed to count phantom makes), every 2nd frame
  .venv/bin/python detect.py footage/game1.mp4 --mode full --stride 2

  # With a fine-tuned model that knows both "ball" and "rim"
  .venv/bin/python detect.py footage/game1.mp4 --model models/hoops.pt
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from common import (default_labels_path, format_time, load_labels, merge_windows, output_dir,
                    write_cache)
from makes import MakeRule, RuleParams

BALL_NAMES = {"sports ball", "ball", "basketball"}
RIM_NAMES = {"rim", "hoop", "basket", "basketball hoop", "basketball-hoop", "net"}


def pick_device(requested):
    if requested != "auto":
        return requested
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return 0
    return "cpu"


def class_ids(model, wanted):
    return [i for i, n in model.names.items() if n.lower() in wanted]


def boxes_for(result, ids):
    out = []
    if result.boxes is None or not ids:
        return out
    xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)
    for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
        if k in ids:
            out.append([float(x1), float(y1), float(x2), float(y2), float(c)])
    return out


def net_motion(gray, prev_gray, rim, global_motion):
    """Mean pixel change in the net area under a rim, minus the whole-frame change (camera pans)."""
    if prev_gray is None:
        return None
    x1, y1, x2, y2 = (int(round(v)) for v in rim[:4])
    w = max(1, x2 - x1)
    h, W = gray.shape
    ya, yb = max(0, y2), min(h, y2 + int(1.2 * w))
    xa, xb = max(0, x1), min(W, x2)
    if yb - ya < 2 or xb - xa < 2:
        return None
    diff = cv2.absdiff(gray[ya:yb, xa:xb], prev_gray[ya:yb, xa:xb])
    return max(0.0, float(diff.mean()) - global_motion)


def iter_frames(cap, spans, stride, fps):
    """Yield (frame_index, t, image, continuous) for each processed frame.
    `continuous` is False on the first frame after a seek (no valid previous frame)."""
    for a, b in spans:
        cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000.0)
        idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        first = True
        while True:
            ok, img = cap.read()
            if not ok:
                break
            t = idx / fps
            if t > b:
                break
            yield idx, t, img, not first
            first = False
            idx += 1
            for _ in range(stride - 1):
                if not cap.grab():
                    return
                idx += 1


def draw(img, balls, rims, t, made_until):
    for x1, y1, x2, y2, c, *rest in rims:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 2)
        net = rest[0] if rest and rest[0] is not None else 0
        cv2.putText(img, f"rim {c:.2f} net {net:.1f}", (int(x1), int(y1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
    for cx, cy, w, h, c in balls:
        cv2.circle(img, (int(cx), int(cy)), int(max(w, h) / 2) + 3, (0, 255, 0), 2)
        cv2.putText(img, f"{c:.2f}", (int(cx) + 8, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(img, format_time(t), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    if t <= made_until:
        cv2.putText(img, "MAKE", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--labels", help="label CSV (default: same name as the video, .csv)")
    ap.add_argument("--mode", choices=["windows", "full"],
                    help="windows = only around labeled makes (fast); full = whole video. "
                         "Default: windows if labels exist, else full")
    ap.add_argument("--before", type=float, default=3.0, help="windows mode: seconds before each label")
    ap.add_argument("--after", type=float, default=1.5, help="windows mode: seconds after each label")
    ap.add_argument("--start", default="0", help="start time (e.g. 2:30)")
    ap.add_argument("--end", help="end time (e.g. 45:00)")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--model", default="yolo11s.pt", help="YOLO weights (default: COCO yolo11s, ball only)")
    ap.add_argument("--rim-model", help="separate YOLO weights for rims, if --model has no rim class")
    ap.add_argument("--imgsz", type=int, default=1280, help="inference size; larger finds smaller balls")
    ap.add_argument("--conf", type=float, default=0.10, help="detector confidence floor")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--net-thresh", type=float, default=None, help="require net motion >= this")
    ap.add_argument("--debug-video", action="store_true", help="also write an annotated video")
    ap.add_argument("--out", help="output root (default: cv-test/output)")
    args = ap.parse_args()

    from ultralytics import YOLO
    from common import parse_time

    video = Path(args.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start = parse_time(args.start)
    end = min(parse_time(args.end), duration) if args.end else duration

    labels_path = Path(args.labels) if args.labels else default_labels_path(video)
    labels = load_labels(labels_path) if labels_path.exists() else []
    mode = args.mode or ("windows" if labels else "full")
    if mode == "windows":
        if not labels:
            sys.exit(f"windows mode needs labels; none found at {labels_path}")
        spans = merge_windows([l["t"] for l in labels if start <= l["t"] <= end],
                              args.before, args.after, start, end)
    else:
        spans = [[start, end]]
    span_secs = sum(b - a for a, b in spans)

    device = pick_device(args.device)
    model = YOLO(args.model)
    rim_model = YOLO(args.rim_model) if args.rim_model else None
    ball_ids = class_ids(model, BALL_NAMES)
    rim_src = rim_model or model
    rim_ids = class_ids(rim_src, RIM_NAMES)
    if not ball_ids:
        sys.exit(f"{args.model} has no ball class (classes: {list(model.names.values())[:20]}...)")
    if not rim_ids:
        print("NOTE: no rim/hoop class in the model, so made baskets can't be detected yet. "
              "This run measures ball visibility only. See README: 'Getting a rim detector'.")

    print(f"{video.name}: {width}x{height} @ {fps:.1f} fps, {format_time(duration)} long")
    print(f"mode={mode}, {len(spans)} span(s), {format_time(span_secs)} to process, stride={args.stride}, "
          f"device={device}, model={args.model}{' + ' + args.rim_model if args.rim_model else ''}")

    out = output_dir(video, args.out)
    writer = None
    if args.debug_video:
        writer = cv2.VideoWriter(str(out / "debug.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / args.stride, (width, height))

    params = RuleParams(net_thresh=args.net_thresh)
    rule = MakeRule(params)
    frames, prev_gray = [], None
    made_until = -1.0
    t0, last_print, done = time.time(), 0.0, 0.0

    for idx, t, img, continuous in iter_frames(cap, spans, args.stride, fps):
        res = model.predict(img, imgsz=args.imgsz, conf=args.conf, device=device, verbose=False,
                            classes=ball_ids + (rim_ids if rim_model is None else []))[0]
        balls = [[(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, c]
                 for x1, y1, x2, y2, c in boxes_for(res, ball_ids)]
        if rim_model is not None:
            rres = rim_model.predict(img, imgsz=args.imgsz, conf=args.conf, device=device,
                                     verbose=False, classes=rim_ids)[0]
            rims = boxes_for(rres, rim_ids)
        else:
            rims = boxes_for(res, rim_ids)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        pg = prev_gray if continuous else None
        gm = 0.0
        if pg is not None:
            small, psmall = cv2.resize(gray, (320, 180)), cv2.resize(pg, (320, 180))
            gm = float(cv2.absdiff(small, psmall).mean())
        rims = [r + [net_motion(gray, pg, r, gm)] for r in rims]
        prev_gray = gray

        fr = {"f": idx, "t": round(t, 3), "balls": [[round(v, 1) if i < 4 else round(v, 3)
                                                     for i, v in enumerate(b)] for b in balls],
              "rims": [[round(v, 1) if (i < 4 or i == 5) and v is not None else
                        (round(v, 3) if v is not None else None) for i, v in enumerate(r)] for r in rims],
              "gm": round(gm, 2)}
        frames.append(fr)
        ev = rule.update(t, idx, fr["balls"], fr["rims"])
        if ev:
            made_until = t + 1.0
            print(f"  MAKE at {format_time(t)}")
        if writer:
            draw(img, balls, rims, t, made_until)
            writer.write(img)

        done += args.stride / fps
        if time.time() - last_print > 5:
            last_print = time.time()
            rate = done / max(1e-6, time.time() - t0)
            print(f"  {format_time(t)}  ({100 * done / max(span_secs, 1e-6):.0f}%, "
                  f"{rate:.2f}x real time)", flush=True)

    cap.release()
    if writer:
        writer.release()

    meta = {"video": str(video), "fps": fps, "width": width, "height": height, "duration": duration,
            "mode": mode, "spans": spans, "stride": args.stride, "model": args.model,
            "rim_model": args.rim_model, "has_rims": bool(rim_ids), "imgsz": args.imgsz}
    write_cache(out / "detections.jsonl", meta, frames)
    with open(out / "events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "seconds", "net_peak", "rim_width_px", "ball_conf"])
        for e in rule.events:
            w.writerow([format_time(e.t), round(e.t, 2), round(e.net_peak, 2), round(e.rim_width, 1),
                        round(e.ball_conf, 3)])

    with_ball = sum(1 for fr in frames if fr["balls"])
    with_rim = sum(1 for fr in frames if fr["rims"])
    n = max(1, len(frames))
    print(f"\nProcessed {len(frames)} frames in {format_time(time.time() - t0)}. "
          f"Ball seen in {100 * with_ball / n:.0f}% of frames, a rim in {100 * with_rim / n:.0f}%. "
          f"{len(rule.events)} make(s) flagged.")
    print(f"Wrote {out / 'detections.jsonl'} and {out / 'events.csv'}"
          f"{' and ' + str(out / 'debug.mp4') if writer else ''}")
    print(f"Next: .venv/bin/python evaluate.py {video}")


if __name__ == "__main__":
    main()
