"""Score detected makes against hand-labeled makes, for one or more games.

Re-runs the make rule on the cached detections, so rule settings can be tuned without re-running
the detector:
  .venv/bin/python evaluate.py footage/game1.mp4 footage/game2.mp4
  .venv/bin/python evaluate.py footage/*.mp4 --net-thresh 4 --max-gap 1.0
"""
import argparse
import sys
from pathlib import Path

from common import default_labels_path, format_time, load_labels, output_dir, read_cache
from makes import RuleParams, run_rule

GAME_SECONDS = 40 * 60


def match(labels, events, tol):
    """Greedy nearest-in-time matching. Returns (matched pairs, missed labels, phantom events)."""
    pairs, used = [], set()
    for lab in labels:
        best, best_d = None, None
        for j, ev in enumerate(events):
            if j in used:
                continue
            d = abs(ev.t - lab["t"])
            if d <= tol and (best_d is None or d < best_d):
                best, best_d = j, d
        if best is not None:
            used.add(best)
            pairs.append((lab, events[best]))
    matched_labels = {id(l) for l, _ in pairs}
    missed = [l for l in labels if id(l) not in matched_labels]
    phantoms = [e for j, e in enumerate(events) if j not in used]
    return pairs, missed, phantoms


def ball_above_rim(fr, above_dy=0.3, above_dx=1.5):
    for b in fr["balls"]:
        for r in fr["rims"]:
            w = r[2] - r[0]
            if w <= 0:
                continue
            rx = (b[0] - (r[0] + r[2]) / 2) / w
            ry = (b[1] - (r[1] + r[3]) / 2) / w
            if ry < -above_dy and abs(rx) < above_dx:
                return True
    return False


def visibility(frames, labels, before=2.0, after=0.5):
    """Per labeled make: was the ball seen at all, was a rim seen, and was the ball seen above a rim?"""
    rows = []
    for lab in labels:
        win = [fr for fr in frames if lab["t"] - before <= fr["t"] <= lab["t"] + after]
        if not win:
            continue
        rows.append({
            "label": lab,
            "ball_pct": sum(1 for fr in win if fr["balls"]) / len(win),
            "rim_pct": sum(1 for fr in win if fr["rims"]) / len(win),
            "above": any(ball_above_rim(fr) for fr in win),
        })
    return rows


def pct(x):
    return f"{100 * x:.0f}%"


def verdict(recall, phantoms_per_game):
    if recall >= 0.90 and phantoms_per_game <= 1.0:
        return "WORKS: build the iPhone app"
    if recall >= 0.70:
        return "WORKABLE with confirm/undo; more training data should help"
    return "NOT YET: rethink camera setup or detector before building"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", help="video paths (their detect.py output is looked up)")
    ap.add_argument("--labels", help="label CSV (only with a single video)")
    ap.add_argument("--tolerance", type=float, default=2.0, help="seconds between label and detection")
    ap.add_argument("--net-thresh", type=float, default=None)
    ap.add_argument("--max-gap", type=float, default=None)
    ap.add_argument("--below-dx", type=float, default=None)
    ap.add_argument("--min-ball-conf", type=float, default=None)
    ap.add_argument("--out", help="output root (default: cv-test/output)")
    args = ap.parse_args()
    if args.labels and len(args.videos) > 1:
        sys.exit("--labels only works with a single video")

    params = RuleParams()
    for name in ("net_thresh", "max_gap", "below_dx", "min_ball_conf"):
        if getattr(args, name) is not None:
            setattr(params, name, getattr(args, name))

    lines = ["# Made-basket detection report", "",
             f"Rule: {params}", f"Match tolerance: ±{args.tolerance}s", ""]
    tot = {"labels": 0, "caught": 0, "phantoms": 0, "full_secs": 0.0, "vis": []}
    any_rims = False

    for v in args.videos:
        video = Path(v)
        cache = output_dir(video, args.out) / "detections.jsonl"
        if not cache.exists():
            lines += [f"## {video.name}", "", f"No detections yet. Run: `detect.py {video}`", ""]
            continue
        meta, frames = read_cache(cache)
        labels_path = Path(args.labels) if args.labels else default_labels_path(video)
        labels = load_labels(labels_path) if labels_path.exists() else []
        frame_times = [fr["t"] for fr in frames]

        def covered(t):
            return any(abs(ft - t) <= 1.0 for ft in frame_times)

        in_scope = [l for l in labels if covered(l["t"])]
        events = run_rule(frames, params)
        pairs, missed, phantoms = match(in_scope, events, args.tolerance)
        vis = visibility(frames, in_scope)
        processed = sum(b - a for a, b in meta["spans"])
        full = meta["mode"] == "full"
        any_rims |= meta.get("has_rims", False)

        lines += [f"## {video.name}", "",
                  f"- Processed {format_time(processed)} ({meta['mode']} mode, every {meta['stride']} frame(s), "
                  f"{meta['width']}x{meta['height']} @ {meta['fps']:.0f} fps, model {meta['model']}"
                  f"{' + ' + meta['rim_model'] if meta.get('rim_model') else ''})",
                  f"- Ball detected in {pct(sum(1 for f in frames if f['balls']) / max(1, len(frames)))} of frames; "
                  f"rim in {pct(sum(1 for f in frames if f['rims']) / max(1, len(frames)))}"]
        if not labels:
            lines += [f"- No labels found at `{labels_path}`, so only detection rates are shown.", ""]
            continue
        if not meta.get("has_rims"):
            lines += ["- The model has no rim class, so makes can't be flagged yet (visibility only)."]

        if vis:
            lines += [f"- Around labeled makes (2 s before to 0.5 s after): ball seen in "
                      f"{pct(sum(r['ball_pct'] for r in vis) / len(vis))} of frames on average; "
                      f"ball seen at all for {sum(1 for r in vis if r['ball_pct'] > 0)}/{len(vis)} makes; "
                      f"ball seen above a rim for {sum(1 for r in vis if r['above'])}/{len(vis)} makes"]
        lines += [f"- Makes labeled (in processed range): {len(in_scope)} of {len(labels)}",
                  f"- **Caught: {len(pairs)}/{len(in_scope)}"
                  f"{' (' + pct(len(pairs) / len(in_scope)) + ')' if in_scope else ''}**",
                  f"- **Phantom makes: {len(phantoms)}**"
                  + ("" if full else " (windows mode only looks near real makes, so this undercounts; "
                                     "use --mode full for a real phantom rate)")]
        if full and processed > 0:
            lines += [f"- Phantoms per 40 min: {len(phantoms) * GAME_SECONDS / processed:.1f}"]
        if missed:
            lines += ["", "Missed makes (check these in the video / debug video):"]
            lines += [f"  - {format_time(l['t'])}{' ' + l['hoop'] if l['hoop'] else ''}"
                      f"{' (' + l['note'] + ')' if l['note'] else ''}" for l in missed]
        if phantoms:
            lines += ["", "Phantom makes:"]
            lines += [f"  - {format_time(e.t)} (net {e.net_peak:.1f}, rim {e.rim_width:.0f}px)" for e in phantoms]
        hoops = sorted({l["hoop"] for l in in_scope if l["hoop"]})
        if hoops:
            caught_ids = {id(l) for l, _ in pairs}
            lines += ["", "By hoop: " + ", ".join(
                f"{h} {sum(1 for l in in_scope if l['hoop'] == h and id(l) in caught_ids)}/"
                f"{sum(1 for l in in_scope if l['hoop'] == h)}" for h in hoops)]
        lines += [""]

        tot["labels"] += len(in_scope)
        tot["caught"] += len(pairs)
        if full:
            tot["phantoms"] += len(phantoms)
            tot["full_secs"] += processed
        tot["vis"] += vis

    lines += ["## Overall", ""]
    if tot["labels"]:
        recall = tot["caught"] / tot["labels"]
        lines += [f"- Caught {tot['caught']}/{tot['labels']} labeled makes ({pct(recall)})"]
        if tot["vis"]:
            lines += [f"- Ball seen above a rim before {sum(1 for r in tot['vis'] if r['above'])}/"
                      f"{len(tot['vis'])} makes (upper limit on what the rule can catch)"]
        if tot["full_secs"] > 0:
            ppg = tot["phantoms"] * GAME_SECONDS / tot["full_secs"]
            lines += [f"- Phantom makes per 40 min (full-mode games): {ppg:.1f}",
                      f"- **Verdict: {verdict(recall, ppg)}**"]
        else:
            lines += ["- Run at least one game with `--mode full` to measure phantom makes and get a verdict."]
        if not any_rims:
            lines += ["- No rim detector yet: catch rate is 0 by construction. Use the ball-visibility "
                      "numbers above, then add a rim model (README: 'Getting a rim detector')."]
    else:
        lines += ["- No labeled makes in the processed footage."]

    report = "\n".join(lines) + "\n"
    root = Path(args.out) if args.out else Path(__file__).parent / "output"
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.md").write_text(report)
    print(report)
    print(f"Saved {root / 'report.md'}")


if __name__ == "__main__":
    main()
