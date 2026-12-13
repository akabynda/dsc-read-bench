"""Item 43, title-distance: the distance from each axis' numbers to its label, in points. The core applies the
distances after tight_layout and fits the axes and their labels on the original canvas.
A negative distance can overlap the numbers' boxes if the letters remain separate."""
from ..mutator import Mutator
from ..params import FloatRange
from ..readability import fit_label_distance


def apply(scene, m):
    scene.spec.labelpad = (m.draw("distance"), m.draw("distance"))
    labels = [("main", "x"), ("main", "y")]

    def additional(scene, fig, axes):
        # Keep the first two draws stable. Other axes receive a distance only for a title they actually show.
        for name, ax in axes.items():
            if name == "main" or not ax.get_visible() or not ax.axison:
                continue
            for axis in (ax.xaxis, ax.yaxis):
                if axis.get_visible() and axis.label.get_visible() and axis.label.get_text():
                    axis.labelpad = m.draw("distance")
                    m.record("additional_axes", [name, axis.axis_name])
                    labels.append((name, axis.axis_name))

    def fit(scene, fig, axes):
        # Tick positions depend on the final panel sizes. Keep all unaffected draws, including negative ones.
        distances = m.values["distance"]
        for i, (name, side) in enumerate(labels):
            ax = axes[name]
            axis = ax.xaxis if side == "x" else ax.yaxis
            value = fit_label_distance(axis, m.settings["distance"], scene.panels[0].spec.dpi)
            if value != distances[i]:
                m.record("layout_changes", dict(parameter="distance", axis=[name, side],
                                                drawn=distances[i], effective=value))
                distances[i] = value
        scene.spec.labelpad = tuple(distances[:2])

    scene.on("draw_layout", additional)
    if m.settings["distance"][0] != m.settings["distance"][1]:
        scene.on("draw_final", fit)


MUTATOR = Mutator(
    number=43, _stream_id=63, key="title-distance", stage="draw", title="Distance from the numbers to the label",
    apply=apply,
    params={"distance": FloatRange()},
)
