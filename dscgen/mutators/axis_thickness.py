"""Item 104, axis-thickness: the lines of the axes and the frame get a width in points drawn from [A, B]. Applied at
draw_final to the four spines of every axes; tick marks and curves keep their widths."""
from ..mutator import Mutator
from ..params import FloatRange


def apply(scene, m):
    width = m.draw("width")

    def thicken(scene, fig, axes):
        for ax in axes.values():
            for spine in ax.spines.values():
                spine.set_linewidth(width)
    scene.on("draw_final", thicken)


MUTATOR = Mutator(
    shared=True, number=104, _stream_id=139, key="axis-thickness", stage="draw",
    title="Thickness of the axes and the frame", apply=apply,
    params={"width": FloatRange(lo=0, lo_open=True)},
)
