"""One plot from a config and a seed: the stages in order, each as core defaults, then its mutators, then the core."""
from . import stages
from .draw import render
from .image import ImageState
from .mutator import STAGES, MutatorRun
from .scene import Scene


def _draw_prepare(scene):
    pass


def _draw_execute(scene):
    scene.png = render(scene)


def _image_prepare(scene):
    scene.image = ImageState(scene.png, scene.points["xy"])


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
assert tuple(STAGE_CORE) == STAGES


MAX_SEED = 2**32  # numpy splits larger seeds into 32-bit words, so [seed, k] streams of different plots would collide


def check_seed(seed):
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < MAX_SEED:
        raise ValueError(f"seed {seed!r}: seeds are integers from 0 to 2**32 - 1")


def make_plot(cfg, seed):
    """Make one plot. Returns the Scene: scene.output holds the file bytes, scene.image.ext its extension."""
    from . import MUTATORS
    check_seed(seed)
    scene = Scene(cfg, seed)
    on = [MUTATORS[k] for k in cfg.on_keys()]
    for m in sorted(on, key=lambda m: m.run_order):
        scene.runs[m.key] = MutatorRun(m, cfg.mutators[m.key], scene.key)
    for stage, (prepare, execute) in STAGE_CORE.items():
        prepare(scene)
        for run in scene.runs.values():
            if run.mutator.stage == stage and run.applied:
                run.mutator.apply(scene, run)
        execute(scene)
    return scene
