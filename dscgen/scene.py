"""What a plot is made of, as the stages build it: the window, curves, events, units, the drawing spec and the image.

Mutators read and change these objects. Any attribute may be replaced, including methods of one Event or Curve
(for example `ev.reach = ...`), and callbacks may be registered at named points with `scene.on(point, fn)`.
"""
from dataclasses import dataclass, field

import numpy as np

from . import shapes
from ._bench import generator
from .rules import Rules

# Named points where callbacks run: stage, and the arguments after the scene.
HOOKS = {
    "event_drawn": ("events", "(curve, event, j): event j of the curve was just drawn, or drawn again"),
    "events_placed": ("events", "(): every event is placed and lifted"),
    "curve_prepared": ("curve", "(curve): grid, baseline parts and noise settings are set, nothing is computed yet"),
    "truth": ("curve", "(curve, event, truth): the right answers of an event, a dict that may be changed"),
    "curve_built": ("curve", "(curve): clean, noise and noisy are computed"),
    "layout_done": ("layout", "(): curves are in plot units and in their vertical places"),
    "draw_axes": ("draw", "(fig, axes): the figure and its axes exist, no curve is drawn yet"),
    "draw_curves": ("draw", "(fig, axes): curves, grid, ticks, background and legend are drawn"),
    "draw_labels": ("draw", "(fig, axes): axis labels and title are set; tight_layout comes next"),
    "axes_ready": ("draw", "(fig, axes): newly added axes have their data, limits and formatters; before measuring"),
    "draw_layout": ("draw", "(fig, axes): tight_layout and label distances are set; before canvas fitting"),
    "draw_final": ("draw", "(fig, axes): after tight_layout, just before saving"),
}

BASE_STEP = 0.1    # K between recorded points in generator.make_curve
FINE_STEP = 0.01   # K between points of the truth grid in generator.make_curve


class PlotFailed(Exception):
    """A plot that cannot be made with the drawn values, for example events that do not fit the window. generate()
    skips such a plot and lists it in failed.csv; any other exception stops the run."""


@dataclass
class Window:
    """The shared temperature window: all curves of a plot are recorded within it."""
    mid: float | None = None              # °C; None until the events stage takes it from the base event
    width: float = generator.WINDOW_K     # K
    step: float = BASE_STEP               # K between recorded points of the default grid

    @property
    def start(self):
        return round(self.mid - self.width / 2, 1)  # start on a round 0.1 °C, as generator.make_curve does

    def grid(self):
        """Default recorded temperatures: from start to start + width, about `step` apart. When the points fall on
        0.1 K multiples they are rounded to them, as generator.make_curve does: 1001 points for 100 K."""
        n = int(round(self.width / self.step)) + 1
        T = np.linspace(self.start, self.start + self.width, n)
        on_tenths = self.step == BASE_STEP and abs(self.width - (n - 1) * BASE_STEP) < 1e-9
        return np.round(T, 1) if on_tenths else T

    def fine(self):
        """The truth grid, 0.01 K apart whatever the recording step: 10001 points for 100 K, as generator.make_curve."""
        n = int(round(self.width / FINE_STEP)) + 1
        return np.linspace(self.start, self.start + self.width, n)


def generator_peak(T, ev):
    """generator.peak_shape for the event's current params, height 1 at event_C, computed by shapes.peak_shape (the
    same floats, measured once per skew)."""
    return shapes.peak_shape(T, ev.p["event_C"], ev.p["width_K"], ev.p["skew"])


def generator_step(T, ev):
    """generator.step_shape for the event's current params: 0 to 1, halfway at event_C."""
    return generator.step_shape(T, ev.p["event_C"], ev.p["width_K"])


class Event:
    """One peak or step. `p` is the dict of generator.draw_params: event (type), event_C (top or midpoint), height,
    width_K, skew, and the baseline and noise settings drawn with it. profile(T) is its heat flow in W/g, exo up:
    (sign · height) · shape(T, event), then each wrapper in order.

    kind, is_step, direction, center and height read `p`: change `p` to change them. sign and shape are set from the
    type when the event is made and may be replaced. To reshape an event use wrap_shape, which keeps the reach right:
    the reach of the shape it replaces, mapped by reach_map, or the new profile measured on a grid."""
    SIGN = {"melting": -1, "crystallization": 1, "glass_transition": -1}  # as generator.baseline_and_event

    def __init__(self, params, drawn=True, index=0):
        self.p = params
        self.index = index      # place among the events of its curve, from the left once placed
        self.drawn = drawn      # False: drawn for the sizes of baseline and noise only, not on the curve (item 1, n = 0)
        self.sign = self.SIGN[self.kind]
        self.shape = generator_step if self.is_step else generator_peak  # f(T, event) -> shape of height 1
        self._reach, self._reach_shape = None, None  # a reach function, and the shape it belongs to
        self._reach_wrappers = 0  # and the number of wrappers there were when it was set
        self.wrappers = []      # f(T, y, event) -> y, applied to the profile in order
        self.truth = None       # right answers, set at the curve stage
        self.profile_area = None  # peak integral in W/g × K before the line's display transform
        self.boundary_C = {}    # "start", "end" in recording order, including temperatures outside the recorded grid
        self.plot_points = {}   # applicable event points on the recorded grid -> (x, y) in plot units
        self.rng = None         # stream its params are drawn again from, if they must be
        self.extra = {}         # values of label columns that mutators declare
        self.info = {}          # values for the per-plot record only

    @property
    def kind(self):
        return self.p["event"]

    @property
    def is_step(self):
        return self.kind == "glass_transition"

    @property
    def direction(self):
        return "exo" if self.kind == "crystallization" else "endo"

    @property
    def center(self):
        return self.p["event_C"]

    @property
    def height(self):
        return self.p["height"]

    def unit_shape(self, T):
        return self.shape(T, self)

    def profile(self, T):
        """Heat flow of this event alone, W/g, exo up. Same floats as generator.baseline_and_event for the default."""
        y = (self.sign * self.height) * self.shape(T, self)
        for wrap in self.wrappers:
            y = wrap(T, y, self)
        return y

    @property
    def reach(self):
        """A function (span, level) -> (left, right): how far the event reaches left and right of its center, K, where
        it is within `level` of its height of its levels before and after (gen_events.reach). It belongs to the shape the
        event has now: saved and called after the shape changes, it still gives that shape's reach. The generator's own
        shapes use shapes.generator_reach; a shape set by wrap_shape, or a reach assigned, is used while the shape and
        the number of wrappers stay as they were; any other profile is measured on a grid of ±span."""
        if (self._reach is not None and self.shape is self._reach_shape
                and len(self.wrappers) == self._reach_wrappers):
            return self._reach
        if not self.wrappers and self.shape in (generator_peak, generator_step):
            return lambda span, level: shapes.generator_reach(self, level)
        shape = self.shape
        return lambda span, level: self.measure_reach(span, level, shape)

    @reach.setter
    def reach(self, fn):
        """Give the current shape its reach, a function (span, level) -> (left, right)."""
        self._reach, self._reach_shape, self._reach_wrappers = fn, self.shape, len(self.wrappers)

    def wrap_shape(self, new_shape, reach_map=None):
        """Replace the shape with new_shape(T, event), which may call the shape it replaces (save `old = ev.shape`
        first). The reach of the replaced shape is kept; with reach_map((left, right)) -> (left, right) the new reach is
        that map of it (a mirror swaps the sides, a stretch scales them); without, the new profile is measured."""
        old = self.reach
        if reach_map is None:
            new = lambda span, level: self.measure_reach(span, level, new_shape)  # noqa: E731
        else:
            new = lambda span, level: tuple(float(v) for v in reach_map(old(span, level)))  # noqa: E731
        self.shape = new_shape
        self.reach = new

    def measure_reach(self, span, level, shape=None):
        """The reach measured on the profile, with `shape` (default: the current one), on a grid of ±span, 0.05 K for
        a 100 K span."""
        shape = self.shape if shape is None else shape
        x = np.arange(-span, span, span / 2000)
        T = self.center + x
        y = (self.sign * self.height) * shape(T, self)
        for wrap in self.wrappers:
            y = wrap(T, y, self)
        size = np.abs(y) / self.height
        moving = (size > level) & (size < 1 - level) if self.is_step else size > level
        if not moving.any():
            return 0.0, 0.0
        return float(-x[moving][0]), float(x[moving][-1])


class QuadraticBaseline:
    """offset + slope·u + bow·u², u = -1 at the left window edge, +1 at the right (generator.baseline_and_event)."""

    def __init__(self, offset, slope, bow, mid, half_width):
        self.offset, self.slope, self.bow, self.mid, self.half_width = offset, slope, bow, mid, half_width

    def __call__(self, T):
        u = (T - self.mid) / self.half_width
        return self.offset + self.slope * u + self.bow * u**2


def gaussian_noise(T, sd, rng):
    """generator.make_curve's noise: independent normal numbers with standard deviation sd."""
    return rng.normal(0, sd, T.size)


@dataclass
class Curve:
    index: int
    noise: str                # knob level
    baseline: str             # knob level
    count: int = 1            # events wanted on it; 0 means one event drawn but not drawn on the curve
    direction: str = "heating"            # direction of recording; T stays ascending either way
    rate_K_per_min: float | None = None   # heating rate; ΔH = area / rate
    mass_mg: float | None = None          # sample mass; plots in mW multiply the curve by it
    events: list = field(default_factory=list)
    # curve stage
    T: np.ndarray | None = None           # recorded temperatures, strictly ascending; may be set per curve
    fine: np.ndarray | None = None        # truth grid
    baseline_parts: list = field(default_factory=list)  # callables T -> W/g, summed in order
    noise_sd: float | None = None
    noise_model: object = gaussian_noise                # f(T, sd, rng) -> noise, W/g
    noise_rng: object = None
    clean: np.ndarray | None = None
    noise_values: np.ndarray | None = None
    noisy: np.ndarray | None = None
    # layout stage
    shift: float = 0.0        # vertical shift, W/g, set by the vertical placement
    y_map: object = None      # f(W/g array) -> plot units: the only way from W/g to plot units, for lines and points
    line_kw: dict = field(default_factory=dict)
    name: str = ""            # the curve's name, kept when no legend shows it
    label: str = ""           # the name in the legend, "" if none
    x: np.ndarray | None = None        # drawn line, plot units
    y: np.ndarray | None = None
    y_clean: np.ndarray | None = None  # noise-free curve, plot units
    # draw stage, known right after the curves are plotted
    color: str = ""           # hex color of its first line
    handle: object = None     # its first matplotlib line
    axes_name: str = "main"   # axes of its first line
    direction_marks: list = field(default_factory=list)  # artists marking this line's recording direction
    extra: dict = field(default_factory=dict)  # values of label columns that mutators declare
    info: dict = field(default_factory=dict)   # values for the per-plot record only
    # branches: second lines of this curve (a return loop), each a Curve with branch = 1, 2, ... and parent = this
    branch: int = 0
    branches: list = field(default_factory=list)
    parent: object = None
    source: object = None           # physical line of an additional DSC appearance
    calculated: bool = False        # the curve is derived from a shifted, scaled model

    def add_branch(self, direction, events=()):
        """A second line of this curve, with its own events (Event objects, drawn or not), direction of recording and
        noise, and the curve's index, name, color, mass and rate. Unless a mutator sets them, it takes the curve's grid,
        truth grid, baseline parts, noise size and noise model at the curve stage, and the curve's y_map at the layout
        stage. Its drawn events get label rows with its branch number. Returns the branch."""
        b = Curve(self.index, self.noise, self.baseline, count=len(events), direction=direction,
                  rate_K_per_min=self.rate_K_per_min, mass_mg=self.mass_mg, events=list(events))
        for j, ev in enumerate(b.events):
            ev.index = j
        b.branch, b.parent, b.name = len(self.branches) + 1, self, self.name
        b.noise_model = None
        self.branches.append(b)
        return b

    @property
    def lines(self):
        """This curve and its branches, the curve first."""
        return [self, *self.branches]

    @property
    def drawn_events(self):
        return [ev for ev in self.events if ev.drawn]

    @property
    def highest(self):
        return max(self.events, key=lambda ev: ev.height)

    def baseline_at(self, T):
        out = self.baseline_parts[0](T)
        for part in self.baseline_parts[1:]:
            out = out + part(T)
        return out

    def events_at(self, T):
        """Sum of the drawn events, or None if there are none."""
        total = None
        for ev in self.drawn_events:
            y = ev.profile(T)
            total = y if total is None else total + y
        return total


def line_range(curve, y_of=lambda line: line.y):
    """Lowest and highest value over a curve and all its branches; y_of(line) gives each line's values."""
    ys = [np.asarray(y_of(line), float) for line in curve.lines]
    return float(min(np.nanmin(y) for y in ys)), float(max(np.nanmax(y) for y in ys))


@dataclass
class Units:
    """Plot units and sign, as render.convert applies them."""
    x_unit: str = "°C"        # "°C" or "K"
    y_unit: str = "mW"
    per_mass: bool = True     # W/g × the curve's sample mass in mg = mW
    y_factor: float = 1.0     # any further factor of the plot's numbers
    exo_up: bool = True

    def x(self, T_C):
        return T_C + 273.15 if self.x_unit == "K" else T_C

    def y(self, W_per_g, mass_mg):
        y = W_per_g * mass_mg if self.per_mass else W_per_g
        if self.y_factor != 1:
            y = y * self.y_factor
        return y if self.exo_up else -y


class Scene:
    """One plot while it is being made."""

    def __init__(self, cfg, seed, *, strict=None):
        if strict is not None and not isinstance(strict, bool):
            raise ValueError("strict must be True, False or None")
        self.cfg = cfg
        self.seed = seed
        self.key = seed                 # stream key (dscgen.streams): the seed, or a panel's [seed, 11, panel, try]
        self.panel = 0                  # index of this panel in its figure, row by row; 0: the plot itself
        self.attempt = 0                # the try a panel >= 1 was made on (the last number of its key)
        self.panels = [self]            # the figure's panels, this plot (panel 0) first; one list for every panel
        self.strict_layout = strict     # checked on panel 0 after the final placement
        self.layout_warnings = [] if strict is not None else None
        self.grid = (1, 1)              # (rows, columns) of panels: read on panel 0 after its draw-stage mutators
        self.figure_extra = {}          # label values set at the image stage, which every panel's rows carry
        self.knobs = {}
        self.mass_mg = None             # sample mass of curve 0 (render.sample_mass_mg); every curve has its own
        self.rate_K_per_min = None      # default heating rate of the curves
        self.n_curves = 1
        self.window = Window()
        self.curves = []
        self.appearances = []       # additional lines, without changing the sampled curve count
        self.copies = []            # (view axes, source artist, repeated artist)
        self.calculated = None      # (line spec, measured line, calculated signal)
        self.rules = Rules()            # core defaults, replacements and per-draw restrictions
        self.layout = {}                # what the layout stage chose for plots with several curves
        self.units = None
        self.spec = None                # draw.DrawSpec
        self.axes = {}                  # name -> matplotlib axes, while drawing
        self.axes_meta = {}             # name -> {"panel": int, "rows": bool}, while drawing
        self.line_handles = []          # matplotlib lines of spec.lines, in order, once plotted
        self.title_text = None          # the title as drawn, with its line breaks
        from .texts import Texts
        self.texts = Texts(self)        # the drawing's texts by group: styles, placed texts, boxes
        self.png = None                 # bytes matplotlib saved
        self.geometry = None            # axes geometry captured after saving
        self.points = None              # {"names": [...], "xy": (N, 2) pixels} recorded after saving
        self.image = None               # image.ImageState
        self.output = None              # bytes of the output file
        self._labels = None             # per-figure export cache, populated only after the image stage
        self.runs = {}                  # key -> MutatorRun
        self.applied_keys = []          # actual apply calls on this panel, in execution order
        self.extra = {}                 # values of label columns that mutators declare, the same on every row
        self.info = {}                  # values for the per-plot record only
        self.base_rng = None
        self._hooks = {name: [] for name in HOOKS}
        self._closed = set()
        self.temperature_axes = set()  # copied DSC views without their own curve rows

    @property
    def several(self):
        """True when the plot has several curves or a curve with several events: the rules of gen_multi.py and
        gen_events.py then place and lift events."""
        return len(self.curves) > 1 or any(c.count > 1 for c in self.curves)

    def register_axes(self, name, ax, panel=0, rows=True):
        """Add an axes to the drawing (from a draw hook or spec.make_figure): curves whose first line is on it get
        label rows with its name, panel, limits and box when rows is True; with rows False it carries no rows (its
        curves are not plots of their own) and the rows keep the main axes' columns."""
        if name in self.axes and self.axes[name] is not ax:
            raise KeyError(f"an axes named {name!r} is already registered")
        self.axes[name], self.axes_meta[name] = ax, {"panel": int(panel), "rows": bool(rows)}
        return ax

    def add_inset(self, name, bounds, axes="main"):
        """An axes inside another, at bounds (x0, y0, width, height) in fractions of that axes,
        registered without rows: the rows and their box columns stay the main axes'. From a draw hook."""
        return self.register_axes(name, self.axes[axes].inset_axes(bounds), rows=False)

    def on_axes_ready(self, fn):
        """Configure existing axes at draw_labels and later axes when configure_axes is called.

        The callback receives only the axes being configured; scene.axes holds the whole drawing. Callbacks that
        draw per shared-axis group must keep their draws between calls, so a late twin takes its group's value.
        """
        self.on("draw_labels", fn)
        self.on("axes_ready", fn)

    def configure_axes(self, name, *, temperature=False):
        """Apply axis settings to a late axes after filling it, before measuring its labels for placement.

        temperature marks a copied DSC view whose x axis uses the plot's temperature unit, even without row curves.
        """
        if temperature:
            self.temperature_axes.add(name)
        ax = self.axes[name]
        self.fire("axes_ready", ax.figure, {name: ax})

    def number(self, value, decimals):
        """A number for a text on the plot, in the plot's number style (spec.numbers): decimal comma, minus sign."""
        from .numbers import NumberStyle
        style = self.spec.numbers if self.spec is not None else NumberStyle()
        return style.text(value, decimals)

    def on(self, point, fn):
        if point not in self._hooks:
            raise KeyError(f"unknown hook point {point!r}; points are {list(HOOKS)}")
        if point in self._closed:
            raise RuntimeError(f"hook point {point!r} has already passed; register it from an earlier stage")
        self._hooks[point].append(fn)

    def fire(self, point, *args):
        for fn in list(self._hooks[point]):
            fn(self, *args)

    def close(self, *points):
        """The core marks points it will not reach again."""
        self._closed.update(points)
