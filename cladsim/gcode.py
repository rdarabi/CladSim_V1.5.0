"""G-code parser for laser cladding / DED toolpaths.

Supported: G0/G1 (linear), G2/G3 (arcs with I/J, linearised), G4 (dwell, P=ms or S=s),
G20/G21 (inch/mm), G90/G91 (abs/rel), G92 (set position), M82/M83 (E abs/rel),
F (mm/min), S (laser power word), configurable laser-on / laser-off M-codes.

Laser-on rule:
  'auto'      : M-code control if on/off codes are present in the file, else
                extrusion (E increasing on G1) if E words exist, else every G1 deposits.
  'mcode'     : laser on between on-code and off-code, only during G1/G2/G3 moves.
  'extrusion' : G1/G2/G3 moves with positive E increment deposit.
  'all_g1'    : every G1/G2/G3 move deposits.
"""
import math
import re
import numpy as np

_WORD = re.compile(r"([A-Za-z])\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def _strip_comment(line):
    line = re.sub(r"\(.*?\)", "", line)
    if ";" in line:
        line = line[: line.index(";")]
    return line.strip()


def _codes(s):
    out = set()
    for c in str(s).replace(" ", "").upper().split(","):
        if c:
            m = re.match(r"([A-Z])0*(\d+)", c)
            if m:
                out.add((m.group(1), int(m.group(2))))
    return out


class Toolpath:
    """Arrays of piecewise-linear segments with timing (SI: m, s, W)."""

    def __init__(self, segs):
        a = np.asarray(segs, float).reshape(-1, 10)
        self.p0 = a[:, 0:3]
        self.p1 = a[:, 3:6]
        self.t0 = a[:, 6]
        self.t1 = a[:, 7]
        self.power = a[:, 8]
        self.on = a[:, 9] > 0.5
        self.t_end = float(self.t1[-1]) if len(a) else 0.0

    def __len__(self):
        return len(self.t0)

    def state(self, t):
        """Laser position, direction (unit, xy), power at time t."""
        if len(self) == 0:
            return np.zeros(3), np.array([1.0, 0.0]), 0.0, False
        i = int(np.searchsorted(self.t1, t, side="right"))
        if i >= len(self):
            return self.p1[-1].copy(), np.array([1.0, 0.0]), 0.0, False
        dur = self.t1[i] - self.t0[i]
        w = 0.0 if dur <= 0 else (t - self.t0[i]) / dur
        p = self.p0[i] + w * (self.p1[i] - self.p0[i])
        d = self.p1[i, :2] - self.p0[i, :2]
        n = np.hypot(*d)
        if n < 1e-12:
            j = i - 1
            d = np.array([1.0, 0.0])
            while j >= 0:
                dd = self.p1[j, :2] - self.p0[j, :2]
                if np.hypot(*dd) > 1e-12:
                    d = dd / np.hypot(*dd)
                    break
                j -= 1
        else:
            d = d / n
        on = bool(self.on[i])
        return p, d, (self.power[i] if on else 0.0), on

    def next_on_time(self, t):
        idx = np.nonzero(self.on & (self.t1 > t))[0]
        if len(idx) == 0:
            return math.inf
        return max(float(self.t0[idx[0]]), t)

    def deposit_segments(self):
        return np.nonzero(self.on & (np.linalg.norm(self.p1 - self.p0, axis=1) > 0))[0]

    def layer_height(self):
        idx = self.deposit_segments()
        if len(idx) == 0:
            return None
        z = np.unique(np.round(np.concatenate([self.p0[idx, 2], self.p1[idx, 2]]) * 1e6) / 1e6)
        if len(z) < 2:
            return None
        dz = np.diff(z)
        dz = dz[dz > 1e-6]
        return float(np.median(dz)) if len(dz) else None


def parse_gcode(text, power_mode="fixed", fixed_power=1000.0, s_to_watt=1.0,
                laser_rule="auto", on_codes="M3,M4", off_codes="M5",
                rapid_feed_mm_s=100.0, default_feed_mm_s=10.0, feed_override=1.0,
                z_offset_mm=0.0, arc_seg_mm=0.5):
    on_set, off_set = _codes(on_codes), _codes(off_codes)
    lines = [_strip_comment(l) for l in text.splitlines()]
    lines = [l.upper() for l in lines if l]
    all_words = [_WORD.findall(l) for l in lines]

    has_m = any((w[0], int(float(w[1]))) in on_set | off_set for ws in all_words for w in ws if w[0] == "M")
    has_e = any(w[0] == "E" for ws in all_words for w in ws)
    rule = laser_rule
    if rule == "auto":
        rule = "mcode" if has_m else ("extrusion" if has_e else "all_g1")

    unit = 1.0  # mm
    absolute = True
    e_abs = True
    pos = np.array([0.0, 0.0, 0.0])
    e = 0.0
    feed = default_feed_mm_s * 60.0
    motion = 0
    laser = False
    S = None
    t = 0.0
    segs = []

    def power_now():
        if power_mode == "S" and S is not None:
            return S * s_to_watt
        return fixed_power

    def add_move(p_new, dep, rapid):
        nonlocal t
        L = float(np.linalg.norm(p_new - pos))
        v = (rapid_feed_mm_s if rapid else feed / 60.0 * feed_override)
        v = max(v, 1e-6)
        dt = L / v
        if L > 0:
            segs.append([*(pos * 1e-3), *(p_new * 1e-3), t, t + dt,
                         power_now() if dep else 0.0, 1.0 if dep else 0.0])
        t += dt

    for words in all_words:
        d = {}
        gs, ms = [], []
        for k, v in words:
            if k == "G":
                gs.append(float(v))
            elif k == "M":
                ms.append(int(float(v)))
            else:
                d[k] = float(v)
        for m in ms:
            if ("M", m) in on_set:
                laser = True
            if ("M", m) in off_set:
                laser = False
            if m == 82:
                e_abs = True
            if m == 83:
                e_abs = False
        if "S" in d:
            S = d["S"]
        if "F" in d:
            feed = d["F"] * unit
        dwell = False
        for g in gs:
            gi = int(round(g))
            if gi in (0, 1, 2, 3):
                motion = gi
            elif gi == 4:
                dwell = True
            elif gi == 20:
                unit = 25.4
            elif gi == 21:
                unit = 1.0
            elif gi == 90:
                absolute = True
            elif gi == 91:
                absolute = False
            elif gi == 92:
                for i, ax in enumerate("XYZ"):
                    if ax in d:
                        pos[i] = d[ax] * unit + (z_offset_mm if ax == "Z" else 0.0)
                if "E" in d:
                    e = d["E"]
                d = {}
        if dwell:
            dur = d.get("P", 0.0) / 1000.0 if "P" in d else d.get("S", 0.0)
            if dur > 0:
                segs.append([*(pos * 1e-3), *(pos * 1e-3), t, t + dur, 0.0, 0.0])
                t += dur
            continue
        if not any(ax in d for ax in "XYZE"):
            continue
        new = pos.copy()
        for i, ax in enumerate("XYZ"):
            if ax in d:
                val = d[ax] * unit
                if ax == "Z":
                    val = val + (z_offset_mm if absolute else 0.0)
                new[i] = val if absolute else pos[i] + val
        de = 0.0
        if "E" in d:
            de = d["E"] - e if e_abs else d["E"]
            e = d["E"] if e_abs else e + d["E"]
        if motion == 0:
            dep = False
        elif rule == "mcode":
            dep = laser and (S is None or S > 0 or power_mode != "S")
        elif rule == "extrusion":
            dep = de > 0
        else:
            dep = True
        if motion in (2, 3) and ("I" in d or "J" in d):
            c = pos[:2] + np.array([d.get("I", 0.0), d.get("J", 0.0)]) * unit
            r = np.linalg.norm(pos[:2] - c)
            a0 = math.atan2(pos[1] - c[1], pos[0] - c[0])
            a1 = math.atan2(new[1] - c[1], new[0] - c[0])
            if motion == 2:   # CW
                if a1 >= a0:
                    a1 -= 2 * math.pi
            else:
                if a1 <= a0:
                    a1 += 2 * math.pi
            n = max(2, int(abs(a1 - a0) * r / arc_seg_mm) + 1)
            z0 = pos[2]
            for s in range(1, n + 1):
                a = a0 + (a1 - a0) * s / n
                q = np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a), z0 + (new[2] - z0) * s / n])
                add_move(q, dep, False)
                pos = q
            pos = new
        else:
            add_move(new, dep, motion == 0)
            pos = new
    tp = Toolpath(segs)
    tp.rule_used = rule
    return tp
