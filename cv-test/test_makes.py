"""Unit tests for the make rule on synthetic ball tracks.  Run: .venv/bin/python -m unittest test_makes"""
import unittest

from makes import RuleParams, run_rule

RIM = [480, 300, 520, 310, 0.9]  # 40 px wide rim centred at (500, 305)
FPS = 30


def track(points, t0=0.0, net=None, rim=RIM):
    """points: list of (x, y) ball centres, one per frame (None = ball not seen)."""
    frames = []
    for i, pt in enumerate(points):
        n = net[i] if net else 0.0
        frames.append({
            "f": i, "t": t0 + i / FPS,
            "balls": [] if pt is None else [[pt[0], pt[1], 10, 10, 0.8]],
            "rims": [rim + [n]],
        })
    return frames


def arc(x0, y0, x1, y1, n):
    return [(x0 + (x1 - x0) * k / (n - 1), y0 + (y1 - y0) * k / (n - 1)) for k in range(n)]


SWISH = arc(470, 200, 500, 290, 10) + arc(500, 300, 500, 350, 6)  # drops through the rim


class MakeRuleTests(unittest.TestCase):
    def test_swish_is_a_make(self):
        events = run_rule(track(SWISH))
        self.assertEqual(len(events), 1)

    def test_rim_out_is_not_a_make(self):
        # Ball comes down to rim level then kicks out sideways and falls outside the rim.
        pts = arc(470, 200, 500, 300, 10) + arc(530, 300, 600, 380, 8)
        self.assertEqual(run_rule(track(pts)), [])

    def test_ball_never_above_rim(self):
        # Ball passes below/beside the rim (e.g. a pass under the basket).
        pts = arc(400, 340, 600, 340, 15)
        self.assertEqual(run_rule(track(pts)), [])

    def test_slow_drop_outside_gap_is_rejected(self):
        # Above the rim, ball lost for 2 s, then seen below: too long to be one shot.
        pts = arc(480, 200, 500, 270, 5) + [None] * 60 + arc(500, 330, 500, 360, 4)
        self.assertEqual(run_rule(track(pts)), [])

    def test_cooldown_merges_duplicate_triggers(self):
        # Ball bounces back up inside the net and drops again within the cooldown.
        pts = SWISH + arc(500, 350, 500, 250, 5) + arc(500, 250, 500, 340, 5)
        self.assertEqual(len(run_rule(track(pts))), 1)

    def test_two_separate_makes(self):
        frames = track(SWISH) + track(SWISH, t0=10.0)
        self.assertEqual(len(run_rule(frames)), 2)

    def test_net_requirement(self):
        params = RuleParams(net_thresh=5.0)
        # Ball drops in line with the rim but the net never moves (in front of / behind it).
        self.assertEqual(run_rule(track(SWISH), params), [])
        # Same path with the net moving as the ball goes through.
        net = [0.0] * 9 + [8.0] * 7
        self.assertEqual(len(run_rule(track(SWISH, net=net), params)), 1)

    def test_tiny_far_rim_ignored(self):
        small = [495, 303, 500, 306, 0.9]  # 5 px wide
        pts = arc(497, 290, 497, 299, 5) + arc(497, 310, 497, 315, 4)
        self.assertEqual(run_rule(track(pts, rim=small)), [])

    def test_camera_pan_keeps_relative_geometry(self):
        # Whole scene shifts 8 px/frame (operator panning): ball and rim move together.
        frames = []
        for i, (x, y) in enumerate(SWISH):
            dx = 8 * i
            frames.append({"f": i, "t": i / FPS, "balls": [[x + dx, y, 10, 10, 0.8]],
                           "rims": [[RIM[0] + dx, RIM[1], RIM[2] + dx, RIM[3], 0.9, 0.0]]})
        self.assertEqual(len(run_rule(frames)), 1)


if __name__ == "__main__":
    unittest.main()
