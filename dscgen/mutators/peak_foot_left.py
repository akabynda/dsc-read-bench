"""Item 12, peak-foot-left: each slope of every drawn peak, before and after its top c, is made of two slopes with the
same top: the old one with the share 1 − u of the height, and the old one stretched k times along the temperature with
the share u, M(x) = (1 − u)·P(c ∓ x) + u·P(c ∓ x/k) at a distance x ≥ 0 from the top (shapes are in the heating frame).
The slope is then squeezed along the temperature so that its reach at half height stays: P(c ∓ x) → M(x·x₂/x₁), where
P(c ∓ x₁) = M(x₂) = 1/2. Each slope draws its own u and k.

The shape uses x₁ and x₂ as exact roots, found at once by item 11's fall_to on the generator's peak (item 11's
unit_slope: shapes.unit_peak and shapes.exponnorm_pdf), or on the replaced shape itself if it is not the generator's.
The reach at half height is the old slopes' x₁, exact (item 11, following, builds its shape on it). The reach at the
placement level, needed for every redraw of every event and for placement only, is read for the generator's peak from
a table per unit width over the skew, u and k, built once per process and level (about 0.4 s), as the core tabulates
the generator's own reach per skew: 4-point Lagrange interpolation in skew (0.3 to 1 by 0.05, and the Gaussian), u
(0.05 to 0.5 by 0.01) and ln k (k from 1 to 8, 33 points), within TABLE_ERROR (0.2 %) of the exact reach; the error
comes from the generator's unit shapes, measured on a 0.001 grid, which change in small jumps from one skew to the next
(shapes.skewed_reach_per_width has the same). Outside the table it is found as roots (about 1.5 ms).

This mutator runs before item 11 (order 10.5), so it meets the generator's peak: the two commute, as both keep each
slope's reach at half height and 11 stretches a slope along the temperature."""
import math

import numpy as np

from ..mutator import Mutator
from ..params import FloatRange
from ..scene import generator_peak
from .peak_skew import fall_to, half_height_parts, unit_slope

SIDES = np.array([-1.0, 1.0])  # before and after the top
TABLE_SKEWS = np.round(np.linspace(0.3, 1.0, 15), 2)  # skews of skewed generator peaks, [0.3, 1]
TABLE_SHARES = np.round(np.linspace(0.05, 0.5, 46), 2)
TABLE_LN_STRETCH = np.linspace(0.0, math.log(8.0), 33)
TABLE_ERROR = 2e-3  # the tabulated reach is within this share of the exact one (tests/test_mut_peak_foot_left.py)
_tables = {}        # level -> (Gaussian slope [share, ln k], skewed slopes {side: [skew, share, ln k]}), per width


class Slopes:
    """Both slopes of a peak: the old ones P(∓x), P a function of signed distances from the top in some unit, each
    mixed with itself stretched k times with the share u, then squeezed back to its old reach at half height. half: a
    first guess of the old slopes' half-height distance in that unit; level: the first level whose reach is found."""

    def __init__(self, P, u, k, half, level):
        self.P, self.u, self.k = P, np.asarray(u, float), np.asarray(k, float)
        # at once, before and after the top: x1 of the old slopes and x2 of the mixed ones at 1/2, the mixed at `level`
        sides, u6, k6 = np.repeat(SIDES, 3), np.repeat(self.u, 3) * np.tile([0, 1, 1], 2), np.repeat(self.k, 3)
        levels = np.tile([0.5, 0.5, level], 2)
        x = fall_to(lambda x: self.mixed(x, sides, u6, k6), levels, half * np.tile([1, 1, 2.5], 2) * k6)
        self.x1 = x[[0, 3]]
        self.squeeze = x[[1, 4]] / self.x1
        self.reaches = {0.5: self.x1, level: x[[2, 5]] / self.squeeze}

    def mixed(self, x, sides, u, k):
        """(1 − u)·P(s·x) + u·P(s·x/k), with one call of P."""
        y = self.P(np.concatenate([sides * x, sides * x / k]))
        return (1 - u) * y[:x.size] + u * y[x.size:]

    def reach(self, level):
        """(before, after): how far the new slopes reach before they fall to `level` (0 < level < 1)."""
        if level not in self.reaches:
            if not 0 < level < 1:
                raise ValueError(f"a peak's reach is measured at a level between 0 and 1, not {level}")
            x = fall_to(lambda x: self.mixed(x, SIDES, self.u, self.k), [level, level], self.x1 * self.k)
            self.reaches[level] = x / self.squeeze
        return self.reaches[level]


def exact_reach(skew, side, u, k, level):
    """The reach at `level` of one new slope (side −1 before the top, +1 after) of a generator peak of this skew, in
    its widths at half height, for arrays u and k: roots, all at once."""
    P, x1 = unit_slope(skew), half_height_parts(skew)[0 if side < 0 else 1]
    u, k = np.asarray(u, float).ravel(), np.asarray(k, float).ravel()
    uu, kk = np.tile(u, 2), np.tile(k, 2)
    levels = np.repeat([0.5, level], u.size)  # x2 of each slope, then its reach before the squeeze
    x = fall_to(lambda x: (1 - uu) * P(side * x) + uu * P(side * x / kk), levels,
                x1 * kk * np.repeat([1.0, 2.5], u.size))
    return x[u.size:] * x1 / x[:u.size]


def table(level):
    """The reach per width at `level` on the table's nodes, built once per process and level."""
    if level not in _tables:
        u, k = np.meshgrid(TABLE_SHARES, np.exp(TABLE_LN_STRETCH), indexing="ij")

        def nodes(skew, side):
            return exact_reach(skew, side, u, k, level).reshape(u.shape)
        _tables[level] = (nodes(0.0, 1), {side: np.array([nodes(float(s), side) for s in TABLE_SKEWS])
                                          for side in (-1, 1)})
    return _tables[level]


def lagrange(grid, x):
    """First of the 4 nodes of an evenly spaced grid around x, and their Lagrange weights at x."""
    h = grid[1] - grid[0]
    i = min(max(int((x - grid[0]) // h) - 1, 0), grid.size - 4)
    t = (x - grid[i]) / h
    return i, np.array([-(t - 1) * (t - 2) * (t - 3) / 6, t * (t - 2) * (t - 3) / 2, -t * (t - 1) * (t - 3) / 2,
                        t * (t - 1) * (t - 2) / 6])


def tabulated_reach(skew, u, k, level):
    """(before, after): the new slopes' reach at `level` in widths from the table, or None outside it (skew 0 or in
    [0.3, 1], each u in [0.05, 0.5], each k in [1, 8])."""
    inside = (skew == 0 or TABLE_SKEWS[0] <= skew <= TABLE_SKEWS[-1]) and all(
        TABLE_SHARES[0] <= v <= TABLE_SHARES[-1] for v in u) and all(1 <= v <= 8 for v in k)
    if not inside:
        return None
    gaussian, skewed = table(level)
    out = []
    for side, share, stretch in zip((-1, 1), u, k):
        i, wu = lagrange(TABLE_SHARES, share)
        j, wk = lagrange(TABLE_LN_STRETCH, math.log(stretch))
        if skew == 0:
            out.append(float(wu @ gaussian[i:i + 4, j:j + 4] @ wk))
        else:
            s, ws = lagrange(TABLE_SKEWS, skew)
            out.append(float(np.einsum("a,abc,b,c->", ws, skewed[side][s:s + 4, i:i + 4, j:j + 4], wu, wk)))
    return out


def apply(scene, m):
    def drawn(scene, curve, ev, j):
        if ev.is_step or not ev.drawn:
            return
        drawn_values = [(m.draw("share", into=ev), m.draw("stretch", into=ev)) for _ in range(2)]  # before, after
        (u_before, k_before), (u_after, k_after) = drawn_values
        old = ev.shape
        fast = old is generator_peak
        slopes = []  # exact roots, found once when first needed

        def get():
            if not slopes:
                if fast:  # distances in widths at half height
                    P, half = unit_slope(ev.p["skew"]), 0.5
                else:     # distances in K, on the replaced shape
                    P, half = (lambda t: old(ev.center + t, ev)), ev.p["width_K"] / 2
                slopes.append(Slopes(P, [u_before, u_after], [k_before, k_after], half, scene.rules.reach_level))
            return slopes[0]

        def new_shape(T, e):
            s = get()
            c = e.center
            d = T - c
            side = (d >= 0).astype(int)  # 0 before the top, 1 after
            squeeze = s.squeeze[side]
            return (1 - s.u[side]) * old(c + squeeze * d, e) + s.u[side] * old(c + squeeze * d / s.k[side], e)

        def reach(span, level):
            if fast:
                w = ev.p["width_K"]
                if level == 0.5:  # the old slopes' half-height points, which the new ones keep: exact
                    before, after = half_height_parts(ev.p["skew"])
                    return before * w, after * w
                tabulated = tabulated_reach(ev.p["skew"], (u_before, u_after), (k_before, k_after), level)
                if tabulated is not None:
                    return tabulated[0] * w, tabulated[1] * w
            before, after = get().reach(level) * (ev.p["width_K"] if fast else 1.0)
            return float(before), float(after)

        ev.wrap_shape(new_shape)
        ev.reach = reach  # the new slopes' own reach; wrap_shape alone would measure it on a grid
        scene.rules.place_lone_event = True
    scene.on("event_drawn", drawn)


def lone_reach(share, stretch, level):
    """Both sides' reach at `level` of a Gaussian generator peak with feet (u, k), in its widths: exact."""
    return 2 * float(exact_reach(0.0, 1, [share], [stretch], level)[0])


def warn(settings, cfg):
    count = cfg.mutators.get("event-number", {})
    if count.get("on") and count["count"][1] >= 6:
        return [f"event-number draws up to {count['count'][1]} events per curve: 6 or more peaks with feet often do "
                "not fit the window side by side, and their plots are skipped (with the protocol's numbers and this "
                "mutator alone: 16 % of plots whose curve has 6 events, 2 % at count [0, 6])"]
    return []


MUTATOR = Mutator(
    number=12, key="peak-foot-left", stage="events", title="Peak foot", apply=apply, order=10.5, warn=warn,
    params={"share": FloatRange(lo=0, hi=0.5, hi_open=True), "stretch": FloatRange(lo=1, lo_open=True)},
)
