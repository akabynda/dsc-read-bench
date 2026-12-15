"""One plot from a config and a seed: the stages in order, each as core defaults, then its mutators, then the core.

A figure with panels: panel 0 is the plot itself, on its own streams. When its grid (scene.grid, set by a mutator by
its draw stage) holds more cells, each further panel is a scene of its own, on its own streams, through the stages up
to the drawing; then every panel is drawn into one figure, and the image stage runs once on it."""
import numpy as np

from . import stages, streams
from .chain import ordered_keys
from .draw import render, render_panels
from .image import ImageState
from .mutator import STAGES, MutatorRun
from .scene import PlotFailed, Scene

PANEL_REDRAWS = 5  # a panel >= 1 that cannot be made is made again on its next stream this many times


def _draw_prepare(scene):
    pass


def _draw_execute(scene):
    scene.png = render(scene) if len(scene.panels) == 1 else render_panels(scene)


def _image_prepare(scene):
    """The image of the figure with every panel's points, panel by panel; each panel's span of them is in its
    points["span"]."""
    if len(scene.panels) == 1:
        scene.image = ImageState(scene.png, scene.points["xy"])
        return
    start = 0
    for s in scene.panels:
        s.points["span"] = (start, start + len(s.points["xy"]))
        start += len(s.points["xy"])
    scene.image = ImageState(scene.png, np.concatenate([s.points["xy"] for s in scene.panels]))
    for s in scene.panels[1:]:
        s.image = scene.image


def _image_execute(scene):
    scene.output = scene.image.encode()


STAGE_CORE = {
    "plot": (stages.plot_prepare, stages.plot_execute),
    "events": (stages.events_prepare, stages.events_execute),
    "curve": (stages.curve_prepare, stages.curve_execute),
    "layout": (stages.layout_prepare, stages.layout_execute),
    "draw": (_draw_prepare, _draw_execute),
    "image": (_image_prepare, _image_execute),
}
assert set(STAGE_CORE) == set(STAGES)


MAX_SEED = 2**32  # numpy splits larger seeds into 32-bit words, so [seed, k] streams of different plots would collide


def check_seed(seed):
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < MAX_SEED:
        raise ValueError(f"seed {seed!r}: seeds are integers from 0 to 2**32 - 1")


def _set_runs(scene, cfg, on):
    """The mutators on a scene, in run order: panel 0 runs them all on the plot's streams; a panel >= 1 those of the
    stages before image, each on the panel's key, a shared one on the plot's."""
    runs = []
    for m in on:
        if scene.panel and m.stage == "image":
            continue
        run = MutatorRun(m, cfg.mutators[m.key], scene.seed if m.shared else scene.key)
        scene.runs[m.key] = run
        if run.applied:
            runs.append(run)
    return tuple(runs)


def _stage(scene, stage, execute=True, *, runs=None):
    if runs is None:  # Image replay on a shallow copy has fresh streams and its own trace.
        registry = {k: r.mutator for k, r in scene.runs.items()}
        runs = tuple(scene.runs[k] for k in ordered_keys(registry) if scene.runs[k].applied)
        scene.applied_keys = []
    prepare, run = STAGE_CORE[stage]
    prepare(scene)
    for r in runs:
        if r.mutator.stage == stage:
            scene.applied_keys.append(r.mutator.key)
            r.mutator.apply(scene, r)
    if execute:
        run(scene)


def _up_to_drawing(scene, runs):
    """The stages of one panel up to the drawing: plot, events, curve and layout, then the draw stage's defaults and
    mutators."""
    for stage in STAGES[:STAGES.index("draw")]:
        _stage(scene, stage, runs=runs)
    _stage(scene, "draw", execute=False, runs=runs)


def grid_cells(grid):
    """The number of panels of a grid (rows, columns), each a whole number from 1."""
    ok = (isinstance(grid, (tuple, list)) and len(grid) == 2
          and all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in grid))
    if not ok:
        raise ValueError(f"scene.grid is (rows, columns), whole numbers from 1, not {grid!r}")
    return grid[0] * grid[1]


def _panel(cfg, on, figure, panel, attempt):
    """Panel `panel` >= 1 of the figure, on its try `attempt`: a scene on its own streams (its style knob is the
    figure's, through the plot stage), through the stages up to the drawing."""
    s = Scene(cfg, figure.seed)
    s.panel, s.attempt, s.key = panel, attempt, streams.panel_key(figure.seed, panel, attempt)
    s.panels = figure.panels
    runs = _set_runs(s, cfg, on)
    _up_to_drawing(s, runs)
    return s


def add_panels(scene, cfg, on, *, panel_failures=None):
    """The panels after panel 0 that scene.grid asks for, row by row. A panel that cannot be made (PlotFailed) is made
    again on its next stream, up to PANEL_REDRAWS times; then the figure cannot be made."""
    for p in range(1, grid_cells(scene.grid)):
        for attempt in range(PANEL_REDRAWS + 1):
            try:
                scene.panels.append(_panel(cfg, on, scene, p, attempt))
                break
            except PlotFailed as e:
                failure = e
                if panel_failures is not None:
                    panel_failures.append(dict(panel=p, attempt=attempt, reason=str(e)))
        else:
            raise PlotFailed(f"panel {p} could not be made on {PANEL_REDRAWS + 1} streams; the last: {failure}")


def _prepare_figure(scene, *, panel_failures=None):
    """Run every panel up to the drawing and return panel 0's runs for the image stage."""
    from . import MUTATORS
    cfg = scene.cfg
    on = tuple(MUTATORS[key] for key in ordered_keys(MUTATORS, cfg.on_keys()))
    runs = _set_runs(scene, cfg, on)
    _up_to_drawing(scene, runs)
    add_panels(scene, cfg, on, panel_failures=panel_failures)
    return runs


def make_plot(cfg, seed, *, strict=None):
    """Make one plot, or a figure of panels. Returns the Scene of the plot (panel 0): scene.output holds the file
    bytes, scene.image.ext its extension, scene.panels every panel. With strict=False, scene.layout_warnings
    records unresolved layout risks across all panels. True rejects such plots. None retains the original
    fit checks without the final contact analysis."""
    check_seed(seed)
    scene = Scene(cfg, seed, strict=strict)
    runs = _prepare_figure(scene)
    _draw_execute(scene)
    before = set(scene.extra)
    _stage(scene, "image", runs=runs)
    scene.figure_extra = {k: v for k, v in scene.extra.items() if k not in before}
    return scene
