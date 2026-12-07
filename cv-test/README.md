# Camera make-detection test

Tests whether made baskets can be detected automatically in footage filmed the way we plan to film
live: **one iPhone on a tripod at center court, panned by hand**. Run it on recorded games before
building the iPhone app.

Everything runs locally on the Mac. Game footage, outputs and model weights are git-ignored and
never leave this machine.

## One-time setup

```bash
cd ~/Projects/basketball-scoreboard/cv-test
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 1. Add footage and labels

1. Put the videos in `cv-test/footage/`, e.g. `footage/game1.mp4`.
2. For each video, write down every made basket in `footage/game1.csv` (same name as the video).
   See `labels_example.csv`. It's about 20–30 minutes per game at 2x speed.
   - `time`: when the ball goes through the net, measured from the start of the file.
     Being within about half a second is enough.
   - `hoop`: `left` or `right`, as seen by the camera at center court.
   - `note`: optional. Useful tags are `free throw`, `tip-in`, `panning` and `blocked`.

Label **whole games or whole halves**, not highlights. Missing makes and phantom makes only show
up in continuous footage.

## 2. Quick check: can the ball be seen at all? (minutes)

```bash
.venv/bin/python detect.py footage/game1.mp4
.venv/bin/python evaluate.py footage/game1.mp4
```

With labels present, `detect.py` only processes a few seconds around each labeled make. The
standard model (`yolo11s.pt`, downloaded automatically) knows "sports ball" but **not rims**, so
this first run measures **ball visibility only**. Look at these lines in the report:

- *ball seen at all for X/Y makes*: whether the standard detector finds the ball near makes.
- Add `--debug-video` to `detect.py` to get `output/game1/debug.mp4` with boxes drawn on it.
  Watching 30 seconds of it tells you more than any number.

## 3. Getting a rim detector (needed to flag makes)

You need a model that knows both `ball` and `rim`. There are two routes, and you can combine them:

- **A public dataset.** Search [Roboflow Universe](https://universe.roboflow.com) for "basketball
  hoop" / "basketball rim" datasets. A free account lets you export them in YOLOv8/YOLO11 format.
  Check the license, and check that the camera angles resemble ours. Broadcast and behind-the-hoop
  angles transfer poorly.
- **Your own footage (best).** Save frames from labeled games and draw boxes on them:
  ```bash
  .venv/bin/python extract_frames.py footage/game1.mp4 --random 150
  ```
  This saves frames densely around each make plus random frames to `output/game1/frames/`. Draw
  `ball` and `rim` boxes in a labeling tool such as Label Studio or CVAT (both local, free) or
  Roboflow, and export in YOLO format. 300–500 labeled frames is a reasonable first round.

Train on Apple Silicon (this takes a while; start with fewer epochs to check it runs):
```bash
.venv/bin/yolo detect train model=yolo11s.pt data=path/to/data.yaml imgsz=1280 epochs=50 device=mps
mkdir -p models && cp runs/detect/train/weights/best.pt models/hoops.pt
```
**Never train and evaluate on the same game.** Train on games 1–2 and report on game 3.
Otherwise the numbers look better than they are.

## 4. Full evaluation

```bash
.venv/bin/python detect.py footage/game3.mp4 --model models/hoops.pt --mode full --stride 2
.venv/bin/python evaluate.py footage/game3.mp4
```

`--mode full` processes the whole video, which is needed to count **phantom makes**. On an M1 Pro
at `--imgsz 1280` it processes about 16 frames/s. A 30 fps game at `--stride 2` runs at roughly real
time, so a 48-minute game takes about 50 minutes. Use `--start 10:00 --end 20:00` to try a slice first.
Avoid strides that leave fewer than about 15 processed frames per second: the ball is only above
the rim for a fraction of a second.

The report (`output/report.md`) gives, per game and overall:
- **Caught**: labeled makes the system also flagged, within ±2 s.
- **Phantom makes**: flagged makes with no labeled make nearby, plus the rate per 40 minutes.
- **Ball seen above a rim before X/Y makes**: the upper limit on what the make rule can catch.
  If this number is low, the detector is the problem, not the rule.
- A **verdict**:

| Result on unseen games | Meaning |
|---|---|
| ≥ 90% caught and ≤ 1 phantom per 40 min | Approach works: build the iPhone app |
| 70–90% caught | Workable with confirm/undo on the scoreboard; more training data should help |
| < 70% caught or frequent phantoms | Rethink the camera setup (height, zoom) or detector first |

## Tuning the make rule (no re-detection needed)

`evaluate.py` re-runs the rule on cached detections, so you can try settings quickly:
```bash
.venv/bin/python evaluate.py footage/*.mp4 --net-thresh 4 --max-gap 1.0 --below-dx 0.6
```
- `--net-thresh`: also require the net to move. This filters balls dropping just in front of or
  behind the rim, which is the main side-on risk. Start around 3–6 and compare phantom counts.
- `--max-gap`: the maximum number of seconds between the ball being seen above the rim and below it.
- `--below-dx`: how far off-center below the rim still counts, in rim widths (0.5 is the rim edge).

## Files

| File | Purpose |
|---|---|
| `detect.py` | Runs the detector over a video and caches per-frame ball/rim boxes and net motion |
| `makes.py` | The make rule (pure logic, works relative to the rim, so it tolerates panning) |
| `evaluate.py` | Compares flagged makes against labels and writes the report |
| `extract_frames.py` | Saves frames for labeling and fine-tuning |
| `test_makes.py` | Unit tests for the rule: `.venv/bin/python -m unittest test_makes` |

## Known limits of this test

- **Which hoop scored** is taken from your labels. The live app will use the iPhone's gyroscope,
  which YouTube footage doesn't carry. The hoop breakdown in the report shows if one end is
  harder to detect.
- **YouTube copies are recompressed and often 720p**, which makes the ball blurrier than the live
  feed. Treat results from them as a lower bound.
- Net motion subtracts overall frame change to compensate for panning. During fast pans it is
  still noisy.
