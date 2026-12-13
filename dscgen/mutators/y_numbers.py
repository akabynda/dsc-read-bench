"""Item 45, y-numbers: no numbers on the vertical axis of any axes: the tick numbers are switched off on both sides,
and so is the offset text (the formatter's offset and scientific notation too, so the recorded offset text is empty).
The label column y_numbers_shown is 0 on a plot where it hides the numbers."""
from matplotlib.ticker import ScalarFormatter

from ..mutator import Mutator

LAST = 10_000  # order within the draw stage: after the mutators that add axes


def apply(scene, m):
    scene.extra["y_numbers_shown"] = 0

    def hide(scene, fig, axes):
        for ax in axes.values():
            ax.tick_params(axis="y", which="both", labelleft=False, labelright=False)
            formatter = ax.yaxis.get_major_formatter()
            while hasattr(formatter, "inner"):  # a wrapper another mutator put round the formatter
                formatter = formatter.inner
            if isinstance(formatter, ScalarFormatter):
                formatter.set_useOffset(False)
                formatter.set_scientific(False)
            ax.yaxis.get_offset_text().set_visible(False)
    scene.on_axes_ready(hide)


MUTATOR = Mutator(number=45, _stream_id=67, key="y-numbers", stage="draw", title="Vertical axis without numbers",
                  apply=apply,
                  params={}, order=LAST, columns=("y_numbers_shown",))
