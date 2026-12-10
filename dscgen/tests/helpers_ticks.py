"""Tick-state probe shared by mutator tests."""
import contextlib

from dscgen import MUTATORS, make_plot
from dscgen.mutator import Mutator

from .helpers import with_test_mutators


def axis_state(axis):
    """What an axis holds after drawing, inside its view: major ticks (place, text, number shown, tick marks on each
    side, direction, length), minor places and their marks."""
    lo, hi = sorted(axis.get_view_interval())
    tol = 1e-9 * (hi - lo)
    locs = axis.get_majorticklocs()
    texts = axis.get_major_formatter().format_ticks(locs)  # the texts the axis writes, also on an axis not drawn
    ticks = axis.get_major_ticks(len(locs))
    inside = [i for i, v in enumerate(locs) if lo - tol <= v <= hi + tol]
    minor_locs = axis.get_minorticklocs()
    minor = axis.get_minor_ticks(len(minor_locs)) if len(minor_locs) else []
    minor_in = [i for i, v in enumerate(minor_locs) if lo - tol <= v <= hi + tol]
    return dict(
        view=(lo, hi), locs=[float(locs[i]) for i in inside], texts=[texts[i] for i in inside],
        numbers_shown=[(ticks[i].label1.get_visible(), ticks[i].label2.get_visible()) for i in inside],
        marks=[(ticks[i].tick1line.get_visible(), ticks[i].tick2line.get_visible()) for i in inside],
        direction=[ticks[i].get_tickdir() for i in inside],
        length=[ticks[i].tick1line.get_markersize() for i in inside],
        minor_locs=[float(minor_locs[i]) for i in minor_in],
        minor_marks=[(minor[i].tick1line.get_visible(), minor[i].tick2line.get_visible()) for i in minor_in],
        minor_length=[minor[i].tick1line.get_markersize() for i in minor_in],
        minor_direction=[minor[i].get_tickdir() for i in minor_in], offset_shown=axis.get_offset_text().get_visible())


def probe_apply(scene, m):
    """Draws the figure once more after tight_layout and puts every axes' x and y state in scene.info["probe"]."""
    def measure(scene, fig, axes):
        fig.canvas.draw()
        scene.info["probe"] = {name: {"x": axis_state(ax.xaxis), "y": axis_state(ax.yaxis),
                                      "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
                                      "offset": ax.yaxis.get_offset_text().get_text()} for name, ax in axes.items()}
    scene.on("draw_final", measure)


PROBE = Mutator(9101, "probe-ticks", "draw", {}, probe_apply)


@contextlib.contextmanager
def with_probe():
    """The test mutators and the probe, all off; turn on with cfg.only([...]) and the probe key."""
    with with_test_mutators() as cfg:
        MUTATORS[PROBE.key] = PROBE
        try:
            yield cfg.update({"mutators": {PROBE.key: {"on": False, "p": 1}}})
        finally:
            MUTATORS.pop(PROBE.key, None)


def probed(cfg, keys, seed):
    return make_plot(cfg.only(list(keys) + [PROBE.key]), seed)
