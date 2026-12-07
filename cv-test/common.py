"""Shared helpers: timestamps, label files, detection cache."""
import csv
import json
from pathlib import Path


def parse_time(text):
    """'754.5', '12:34', '12:34.5' or '1:02:03' -> seconds (float)."""
    text = str(text).strip()
    if not text:
        raise ValueError("empty timestamp")
    parts = text.split(":")
    if len(parts) > 3:
        raise ValueError(f"bad timestamp: {text!r}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def format_time(seconds):
    seconds = max(0.0, float(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h >= 1:
        return f"{int(h)}:{int(m):02d}:{s:04.1f}"
    return f"{int(m)}:{s:04.1f}"


def load_labels(path):
    """Read a label CSV: columns time[,hoop][,note]. Lines starting with # are skipped."""
    labels = []
    with open(path, newline="") as f:
        rows = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
    for row in csv.DictReader(rows):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        if not row.get("time"):
            continue
        labels.append({
            "t": parse_time(row["time"]),
            "hoop": row.get("hoop", "").lower(),
            "note": row.get("note", ""),
        })
    labels.sort(key=lambda r: r["t"])
    return labels


def default_labels_path(video_path):
    return Path(video_path).with_suffix(".csv")


def output_dir(video_path, root=None):
    root = Path(root) if root else Path(__file__).parent / "output"
    d = root / Path(video_path).stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_cache(path, meta, frames):
    with open(path, "w") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for fr in frames:
            f.write(json.dumps(fr) + "\n")


def read_cache(path):
    meta, frames = None, []
    with open(path) as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            if i == 0:
                meta = obj["meta"]
            else:
                frames.append(obj)
    return meta, frames


def merge_windows(times, before, after, start=0.0, end=None):
    """Turn label times into merged [a, b] processing windows."""
    spans = []
    for t in sorted(times):
        a, b = max(start, t - before), t + after
        if end is not None:
            b = min(b, end)
        if b <= a:
            continue
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return spans
