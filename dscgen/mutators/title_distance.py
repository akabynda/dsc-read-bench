"""Item 43, title-distance: the distance from each axis' numbers to its label, in points. The core applies the
distances after tight_layout and fits the axes and their labels on the original canvas.
A negative distance lets a label overlap the numbers."""
from ..mutator import Mutator
from ..params import FloatRange


def apply(scene, m):
    scene.spec.labelpad = (m.draw("distance"), m.draw("distance"))

    def additional(scene, fig, axes):
        # Keep the first two draws stable. Other axes receive a distance only for a title they actually show.
        for name, ax in axes.items():
            if name == "main" or not ax.get_visible() or not ax.axison:
                continue
            for axis in (ax.xaxis, ax.yaxis):
                if axis.get_visible() and axis.label.get_visible() and axis.label.get_text():
                    axis.labelpad = m.draw("distance")
                    m.record("additional_axes", [name, axis.axis_name])

    scene.on("draw_layout", additional)


MUTATOR = Mutator(
    number=43, _stream_id=63, key="title-distance", stage="draw", title="Distance from the numbers to the label",
    apply=apply,
    params={"distance": FloatRange()},
)
