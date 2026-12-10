"""Shared ranges and label alignment for axes holding curves or strips."""
from .scene import line_range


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
