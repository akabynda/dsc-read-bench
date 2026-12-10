"""Bounds checks shared by figure and font mutators."""
from .scene import PlotFailed

INCHES = 0.02  # tolerance at the figure edge, 3 px at 150 dpi
MANY_CURVES = 8


def check_fits(scene, fig, axes):
    """PlotFailed when the figure's tight box leaves the figure, or a legend is taller than its axes (drawn over the
    title or beyond the figure)."""
    renderer = fig.canvas.get_renderer()
    box, (width, height) = fig.get_tightbbox(renderer), fig.get_size_inches()
    if box.x0 < -INCHES or box.y0 < -INCHES or box.x1 > width + INCHES or box.y1 > height + INCHES:
        raise PlotFailed(f"the drawing leaves the figure: tight box {box.x0:.2f}, {box.y0:.2f} to {box.x1:.2f}, "
                         f"{box.y1:.2f} in a figure of {width:.2f} x {height:.2f} in")
    for name, ax in axes.items():
        legend = ax.get_legend()
        if legend is None:
            continue
        anchor, frame = legend.get_bbox_to_anchor(), ax.get_window_extent(renderer)
        outside = (anchor.width == 0 and anchor.height == 0
                   and not (frame.x0 < anchor.x0 < frame.x1 and frame.y0 < anchor.y0 < frame.y1))
        if not outside and legend.get_window_extent(renderer).height > frame.height:
            raise PlotFailed(f"the legend of axes {name!r} is taller than the axes")


def many_curves(cfg):
    section = cfg.mutators.get("curve-count")
    return section is not None and section["on"] and section["count"][1] > MANY_CURVES
