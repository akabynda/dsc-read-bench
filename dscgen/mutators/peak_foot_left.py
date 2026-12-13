"""Item 9, peak-foot-left: each slope of every drawn peak, before and after its top c, is made of two slopes with the
same top: the old one with the share 1 − u of the height, and the old one stretched k times along the temperature with
the share u, M(x) = (1 − u)·P(c ∓ x) + u·P(c ∓ x/k) at a distance x ≥ 0 from the top (shapes are in the heating frame).
The slope is then squeezed along the temperature so that its reach at half height stays: P(c ∓ x) → M(x·x₂/x₁), where
P(c ∓ x₁) = M(x₂) = 1/2. Each slope draws its own u and k.

The shape uses x₁ and x₂ as exact roots, found at once by shapes.fall_to on the generator's peak (shapes.unit_slope: shapes.unit_peak and shapes.exponnorm_pdf), or on the replaced shape itself if it is not the generator's.
The reach at half height is the old slopes' x₁, exact (item 8, following, builds its shape on it). The reach at the
placement level, needed for every redraw of every event and for placement only, is read for the generator's peak from
a table per unit width over the skew, u and k, built once per process and level (about 0.4 s), as the core tabulates
the generator's own reach per skew: 4-point Lagrange interpolation in skew (0.3 to 1 by 0.05, and the Gaussian), u
(0.05 to 0.5 by 0.01) and ln k (k from 1 to 8, 33 points), within TABLE_ERROR (0.2 %) of the exact reach; the error
comes from the generator's unit shapes, measured on a 0.001 grid, which change in small jumps from one skew to the next
(shapes.skewed_reach_per_width has the same). Outside the table it is found as roots (about 1.5 ms).

This mutator runs before item 8 (order 7.5), so it meets the generator's peak: the two commute, as both keep each
slope's reach at half height and peak-skew stretches a slope along the temperature."""
import math

import numpy as np

from ..mutator import Mutator
from ..params import FloatRange
from ..scene import generator_peak
from ..shapes import Slopes, half_height_parts, unit_slope, exact_foot_reach as exact_reach, foot_reach as lone_reach

TABLE_SKEWS = np.round(np.linspace(0.3, 1.0, 15), 2)  # skews of skewed generator peaks, [0.3, 1]
TABLE_SHARES = np.round(np.linspace(0.05, 0.5, 46), 2)
TABLE_LN_STRETCH = np.linspace(0.0, math.log(8.0), 33)
TABLE_ERROR = 2e-3  # the tabulated reach is within this share of the exact one (tests/test_mut_peak_foot_left.py)
_tables = {}        # level -> (Gaussian slope [share, ln k], skewed slopes {side: [skew, share, ln k]}), per width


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


def warn(settings, cfg):
    count = cfg.mutators.get("event-number", {})
    if count.get("on") and count["count"][1] >= 6:
        return [f"event-number draws up to {count['count'][1]} events per curve: 6 or more peaks with feet often do "
                "not fit the window side by side, and their plots are skipped (with the protocol's numbers and this "
                "mutator alone: 16 % of plots whose curve has 6 events, 2 % at count [0, 6])"]
    return []


MUTATOR = Mutator(
    number=9, _stream_id=12, key="peak-foot-left", stage="events", title="Peak foot",
    apply=apply, order=7.5, warn=warn,
    params={"share": FloatRange(lo=0, hi=0.5, hi_open=True), "stretch": FloatRange(lo=1, lo_open=True)},
)
