"""Item 106, tick-length: the major ticks of every axes are d points long, d drawn from [A, B] once per plot, and the
minor ticks r·d, r drawn from its own [A, B]."""
from ..mutator import Mutator
from ..params import FloatRange

LAST = 10_000  # order within the draw stage: after the mutators that add axes


def apply(scene, m):
    major = m.draw("length")
    minor = m.draw("minor_share") * major

    def size(scene, fig, axes):
        for ax in axes.values():
            ax.tick_params(axis="both", which="major", length=major)
            ax.tick_params(axis="both", which="minor", length=minor)
    scene.on_axes_ready(size)


MUTATOR = Mutator(
    number=106, _stream_id=141, key="tick-length", stage="draw", title="Length of the ticks", apply=apply, order=LAST,
    params={"length": FloatRange(lo=0, lo_open=True),
            "minor_share": FloatRange(lo=0, hi=1, lo_open=True)},
)
