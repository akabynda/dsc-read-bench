"""Shared ranges and label alignment for axes holding curves or strips."""
import textwrap

from .scene import line_range

RIGHT_AXIS = "right"
LABEL_WIDTH = 12  # characters of a line of a horizontal y label


def fixed_axes(scene):
    """Names of real axes constrained by 35's share/place, available after draw_axes."""
    run = scene.runs.get("right-scale")
    if run is None or not run.applied:
        return ()
    if "strip_axes" in run.values:
        return tuple(run.values["strip_axes"][0])
    return (RIGHT_AXIS,) if RIGHT_AXIS in scene.axes else ()


def break_lines(text):
    """Wrap a horizontal y label at commas and at the common line width."""
    parts = text.split(", ")
    lines = []
    for i, part in enumerate(parts):
        wrapped = textwrap.wrap(part, LABEL_WIDTH) or [""]
        if i < len(parts) - 1:
            wrapped[-1] += ","
        lines += wrapped
    return "\n".join(lines)


def label_groups(fig):
    """The y-label grouper used by matplotlib's align_ylabels, including inset axes without a SubplotSpec."""
    groups = getattr(fig, "_align_label_groups", None)
    if not isinstance(groups, dict) or "y" not in groups or not hasattr(groups["y"], "join"):
        raise RuntimeError("matplotlib's Figure._align_label_groups['y'] is missing, so the vertical label "
                           "cannot be placed left of the strips' numbers; this matplotlib version needs another way")
    return groups["y"]


def align_strip_labels(main, strips):
    """Place the main y label left of all strip numbers; empty strip labels need no repeated measurement."""
    strips = list(strips)
    for ax in strips:
        ax.yaxis.set_label_coords(0, 0.5)
    label_groups(main.figure).join(main, *strips)
