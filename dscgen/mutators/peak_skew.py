"""Item 8, peak-skew: the top of every drawn peak splits its width at half height into the part recorded first (the
low-temperature side; shapes are in the heating frame) and the rest. The first part becomes a random share α of the
width from [A, B]: each slope is stretched along the temperature to its part, P(c + (T − c)·w₋/(α·w)) before the top c
and P(c + (T − c)·w₊/((1 − α)·w)) after it, where w₋ and w₊ are the parts of the shape P it replaces and w = w₋ + w₊.
The top and the whole width stay; the reach of each side scales as its slope does. A plot whose only event is such a
peak places it as several events are placed, whole inside the window.

w₋ and w₊ of the generator's peak are the exact distances from its top to half height: shapes.unit_peak gives them to
its measuring grid (0.001 of the unit shape), and fall_to refines them as roots of the peak, with shapes.exponnorm_pdf.
Item 9 uses unit_slope and fall_to too."""
import numpy as np

from ..shapes import fall_to, half_height_parts, unit_slope
from ..mutator import Mutator
from ..params import FloatRange
from ..scene import generator_peak


def apply(scene, m):
    def drawn(scene, curve, ev, j):
        if ev.is_step or not ev.drawn:
            return
        share = m.draw("share", into=ev)
        old, old_reach = ev.shape, ev.reach
        stretch = []  # (before, after) the top, computed once when first needed

        def factors():
            if not stretch:
                if old is generator_peak:
                    before, after = half_height_parts(ev.p["skew"])
                else:  # a reshaped peak: its reach at half its height is the parts of its width
                    before, after = old_reach(scene.window.width, 0.5)
                width = before + after
                stretch.extend((before / (share * width), after / ((1 - share) * width)))
            return stretch

        def new_shape(T, e):
            before, after = factors()
            c = e.center
            return old(c + np.where(T <= c, before, after) * (T - c), e)

        ev.wrap_shape(new_shape, lambda lr: (lr[0] / factors()[0], lr[1] / factors()[1]))
        scene.rules.set("peak-skew", "place_lone_event", True)  # a slope may reach past the window's edge
    scene.on("event_drawn", drawn)


MUTATOR = Mutator(
    number=8, _stream_id=11, key="peak-skew", stage="events", title="Peak skew", apply=apply,
    params={"share": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
