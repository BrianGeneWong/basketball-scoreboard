"""Made-basket rule, kept free of video/model code so it can be tuned and tested on cached detections.

Each frame supplies the ball candidates and rim boxes found in that frame. Because the camera pans,
positions are compared *relative to the rim in the same frame*, in units of rim width:

    rel_x = (ball_x - rim_center_x) / rim_width      (sideways offset)
    rel_y = (ball_y - rim_center_y) / rim_width      (negative = above the rim)

A make = the ball is seen above the rim, then within `max_gap` seconds is seen below the rim and
horizontally inside it. Optionally the net under that rim must also move (`net_thresh`), which filters
balls that drop just in front of / behind the rim when filmed side-on from center court.
"""
from dataclasses import dataclass, field


@dataclass
class RuleParams:
    min_ball_conf: float = 0.20   # ignore weaker ball detections
    min_rim_conf: float = 0.30
    min_rim_width: float = 8.0    # px; smaller rims are too far away to judge
    above_dy: float = 0.30        # ball centre at least this far above rim centre (rim widths)
    above_dx: float = 1.50        # ...and within this sideways distance
    below_dy: float = 0.45        # ball centre at least this far below rim centre
    below_max_dy: float = 3.0     # ...but not on the floor
    below_dx: float = 0.70        # ...and horizontally inside the rim (half-width is 0.5)
    max_gap: float = 1.20         # s between "above" and "below"
    cooldown: float = 2.0         # s; one make per possession
    net_thresh: float | None = None  # required net-motion score (None = don't require)


@dataclass
class MakeEvent:
    t: float
    frame: int
    rim_width: float
    net_peak: float
    ball_conf: float


@dataclass
class MakeRule:
    params: RuleParams = field(default_factory=RuleParams)
    events: list = field(default_factory=list)
    _armed_at: float | None = None
    _net_peak: float = 0.0
    _last_event_t: float = -1e9
    _prev_ball: tuple | None = None

    def _pick_ball(self, balls):
        p = self.params
        cands = [b for b in balls if b[4] >= p.min_ball_conf]
        if not cands:
            return None
        if self._prev_ball is not None and len(cands) > 1:
            px, py = self._prev_ball
            # Prefer the candidate nearest the last ball, weighted by confidence.
            return min(cands, key=lambda b: ((b[0] - px) ** 2 + (b[1] - py) ** 2) ** 0.5 / max(b[4], 1e-3))
        return max(cands, key=lambda b: b[4])

    def update(self, t, frame, balls, rims):
        """balls: [[cx, cy, w, h, conf], ...]; rims: [[x1, y1, x2, y2, conf, net_motion], ...]"""
        p = self.params
        if self._armed_at is not None and t - self._armed_at > p.max_gap:
            self._disarm()

        ball = self._pick_ball(balls)
        if ball is None:
            return None
        self._prev_ball = (ball[0], ball[1])

        good_rims = [r for r in rims if r[4] >= p.min_rim_conf and (r[2] - r[0]) >= p.min_rim_width]
        if not good_rims:
            return None

        def rel(r):
            w = r[2] - r[0]
            return (ball[0] - (r[0] + r[2]) / 2) / w, (ball[1] - (r[1] + r[3]) / 2) / w, w

        rim = min(good_rims, key=lambda r: abs(rel(r)[0]) + abs(rel(r)[1]))
        rx, ry, rw = rel(rim)
        net = rim[5] if len(rim) > 5 and rim[5] is not None else 0.0

        if self._armed_at is not None:
            self._net_peak = max(self._net_peak, net)

        if ry < -p.above_dy and abs(rx) < p.above_dx:
            if self._armed_at is None:
                self._net_peak = net
            self._armed_at = t  # (re-)arm while the ball is above
            return None

        if (self._armed_at is not None
                and p.below_dy < ry < p.below_max_dy
                and abs(rx) < p.below_dx):
            if p.net_thresh is not None and self._net_peak < p.net_thresh:
                return None  # stay armed: the net may still move in the next few frames
            if t - self._last_event_t >= p.cooldown:
                ev = MakeEvent(t=t, frame=frame, rim_width=rw, net_peak=self._net_peak, ball_conf=ball[4])
                self.events.append(ev)
                self._last_event_t = t
                self._disarm()
                return ev
            self._disarm()
        return None

    def _disarm(self):
        self._armed_at = None
        self._net_peak = 0.0


def run_rule(frames, params=None):
    """frames: cached detection dicts ({f, t, balls, rims}) in time order. Gaps between processed
    windows disarm the rule automatically via max_gap."""
    rule = MakeRule(params or RuleParams())
    for fr in frames:
        rule.update(fr["t"], fr["f"], fr["balls"], fr["rims"])
    return rule.events
