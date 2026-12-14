# dscgen: synthetic DSC plots with mutators

`dscgen` draws DSC plots with the benchmark's own `generator.py` and `render.py` (unchanged) and changes them by *mutators*, each turned on or off and given its intervals in a YAML config. With every mutator off it draws the benchmark's plot, byte for byte as `render.draw` writes it on the same machine. How each mutator works: [docs/mutators/](../docs/mutators/). Run from the repository folder with `python -X utf8`.

## Use

```python
from dscgen import MUTATORS, load, generate

if __name__ == "__main__":                                # needed for worker processes on Windows
    cfg = load().only(["jpeg"]).set("jpeg", quality=[40, 90], p=0.5)
    print(cfg.check())
    generate(cfg, n=1000, first_seed=1_000_000, out_dir="sets/jpeg", workers=8)
```

- `load(*paths)`: the protocol, then each YAML file given as overrides.
- A config is a value. `only(keys)` (these on, the rest off), `set(key or "base", **values)` and `update(dict)` return a new config and check every value against its item's limits. Setting a parameter does not turn its mutator on. `get(key)` shows settings and domains, `on_keys()` lists enabled mutators and `save(path)` writes the config.
- `cfg.check(sample=0, first_seed=0)` lists enabled mutators, values and domains. Warnings consider only enabled mutators with `p > 0`. Entries with `p = 0` still appear as `NEVER APPLIED`. When at least three event mark mutators (items 79–83) are enabled with `p > 0`, the check gives one warning about space for labels. Which labels appear depends on the event type. For example, only peaks have heat labels.
- To estimate the overall skip rate for your settings, use `cfg.check(sample=50, first_seed=1000)`. This dry run makes 50 plots in memory from seed 1000 and reports the share skipped by `PlotFailed` across all causes, example reasons and the time per plot.
- `MUTATORS`: key → mutator (`number`, `stage`, `params`, `describe()`), for scripts that enumerate combinations.
- `generate(cfg, n, first_seed, out_dir, workers)`: seeds `first_seed … first_seed + n − 1` into a new or empty folder; seeds are 0 … 2³² − 1 (numpy would mix up larger ones). `make_plot(cfg, seed)`: one plot in memory.
- `PlotFailed`: raised for a plot that cannot be made with its drawn values (events that do not fit the window, or by a mutator). `generate` skips such a plot; any other exception stops the run, and so does a run in which every plot fails.
- Command line: `python -X utf8 -m dscgen generate CONFIG N FIRST_SEED OUT --workers 8`, `… check [CONFIG] [--sample 50] [--first-seed 1000]`, `… protocol` (the whole protocol, comments included, as one YAML file).

To enumerate combinations of a chosen list, reuse one config and the same seeds. This example makes eight datasets;
the number of datasets doubles for every additional switch. Intervals are sampled within each dataset.

```python
from itertools import combinations
from pathlib import Path
from dscgen import load, generate

if __name__ == "__main__":
    keys = ["noise-level", "curve-count", "jpeg"]
    base = load().set("curve-count", count=[1, 6]).set("jpeg", quality=[40, 90])
    for count in range(len(keys) + 1):
        for selected in combinations(keys, count):
            name = "__".join(selected) or "base"
            generate(base.only(selected), n=100, first_seed=1000,
                     out_dir=Path("sets") / name, workers=4)
```

## Config

The protocol is `protocol/default.yaml` (base knobs and shared word lists) and `protocol/mutators/NNN-key.yaml`, one per mutator (off, `p: 1`, proposed values with their source), read in item order. A dataset config holds only overrides:

```yaml
base:
  units: [K_Wg]            # narrow a knob of the base plot
mutators:
  jpeg: {on: true, p: 0.5, quality: [40, 90]}   # p: share of the plots it is applied to
```

`words` holds word lists that several mutators read, by name: `words.substances`, names of measured materials, is read from `scene.cfg.words["substances"]`. A dataset config may replace a list; each must be non-empty, without repeats.

| Parameter kind | Value | Draw |
|:---|:---|:---|
| `FloatRange`, `IntRange` | `[A, B]` or one number | uniform on [A, B] |
| `Choice` | list of allowed options | one option |
| `Subset` | list of allowed options | a non-empty subset |
| `Words` | a word list | k different words |

Loading rejects values outside the item's limits, A > B, NaN, infinity, unknown names and options. YAML follows 1.2 rules for plain words: only `true`/`false` are booleans (`on`, `no` stay words), numbers are decimal (`010` is ten; `0x10`, `1:30` stay words).

## Stages and hooks

See [mutator dependencies](DEPENDENCIES.md) for the execution order and timing of deferred callbacks.
[Panel rules](RULES.md) describe how a mutator sets a value or callback and narrows a draw's range.
To explore [the mutator chain](TRANSITIONS.md), run `python -X utf8 -m dscgen.transitions chain.html`
from the repository root and open the new HTML file locally.

Each panel follows a single [chain](chain.py). A selection skips steps and preserves the order of those left. In each of six stages, the core sets the defaults, then the stage's mutators run, then the core carries the defaults out. Within a stage (or image step), mutators run by `order` if given, otherwise by item number. Ties are broken by item number.

| Stage | Defaults | Carried out |
|:---|:---|:---|
| plot | knob levels, mass, 10 K/min, one curve | the curves: knobs, mass, rate |
| events | one event per curve; margin 5 K, lift to 1/5, side-by-side placement | draw events; with several, place and lift them |
| curve | recorded grid, 0.01 K truth grid, baseline of the highest event, Gaussian noise | clean, noise, noisy; right answers |
| layout | units, look of the style, drawing spec, `y_map` of each curve; with several curves layout, colors, names, legend | vertical places; curves into plot units |
| draw | — | matplotlib, PNG at 150 dpi, axes geometry, pixel points |
| image | the PNG and its points | the output file |

Panels: a figure of several plots in rows and columns. Panel 0 is the plot itself, on its own streams. A mutator sets `scene.grid = (rows, columns)` on it, at the latest at the draw stage; after panel 0's draw-stage mutators the core makes each further panel `p` (row by row) as a scene of its own (`scene.panel`, its stream key `scene.key = [seed, 11, p, t]`) through the stages plot to layout and the draw stage's defaults and mutators. Every panel draws its own knobs, curves, events, units and texts, with its own text styles; it takes panel 0's `style` knob. A panel runs the mutators of the stages before image on its own streams; a mutator declared `shared=True` runs on the plot's own streams in every panel, so it is applied in all panels or none and draws the same values: a look or fonts shared by the panels come only from such mutators. A panel that raises `PlotFailed` is made again on its next stream (`t` = 1, 2, …, `scene.attempt`), up to `PANEL_REDRAWS` = 5 times; then the figure raises `PlotFailed`. Panel 0 is not made again: it is the plot. The figure is panel 0's `figsize` times (columns, rows); each panel is drawn on its cell as a plot is (its own hooks, axes and texts, a title wrapped to a column's width), then `tight_layout`, every panel's `draw_final` hooks and one save are the figure's, drawn under panel 0's `spec.rc` (each panel's artists also under its own). The image stage runs once, on panel 0's scene, with every panel's points (`points["span"]`: a panel's share of `scene.image.xy`). `make_plot` returns panel 0's scene; `scene.panels` lists every panel. `spec.make_figure` cannot be used with panels (an error), and an axes inside a panel (a right axis, an inset) is registered with `panel=0`.

Mutators may register callbacks, `scene.on(point, fn)`, called `fn(scene, *args)`; a point already passed raises an error. `curve_prepared` fires when a curve's grid, baseline parts and noise settings are set and nothing is computed, for each curve at the end of the curve stage's defaults and for each branch before it is built. A curve part tied to an event (not an event: no rows, no truth) is made with it: its numbers drawn in `event_drawn` (`into=` the event), the event's reach extended by assigning `ev.reach`, so placement counts the part, and the part appended to `curve.baseline_parts` in `curve_prepared`. Points: `event_drawn (curve, event, j)` and `events_placed ()` (events); `curve_prepared (curve)`, `truth (curve, event, truth)` and `curve_built (curve)` (curve); `layout_done ()`; `draw_axes`, `draw_curves`, `draw_labels`, `draw_layout`, `draw_final`, all `(fig, axes)` (draw: before curves, after curves and decoration, after labels, after `tight_layout` and label distances but before fitting the canvas, then before saving).

Axis settings that must reach late insets use `scene.on_axes_ready(fn)`. It runs `fn(scene, fig, axes)` at `draw_labels` for existing axes and on the `axes_ready` hook for each late axes. After filling and registering a late axes, call `scene.configure_axes(name, temperature=True)` for a copied DSC view, or omit `temperature` for another quantity, before measuring its labels and choosing its position. The callback receives only the new axes; `scene.axes` still holds the whole drawing. Per shared-axis random choices must be retained between calls so a late twin keeps the group's setting.

## Scene

What mutators change (`dscgen/scene.py`, `draw.py`, `image.py`):

- `scene`: `knobs`, `mass_mg`, `rate_K_per_min`, `n_curves`, `window` (`mid`, `width` 100 K, `step` 0.1 K; `grid()`, `fine()`), `rules` (`margin_K`, `reach_level`, `lift_ratio`, `max_tries`, `place`, `width_limits`, `mirror_shift`, `lift`, `place_lone_event`, `place_vertically`), `units`, `spec`, `image`, `extra`, `info`.
- A curve: `noise`, `baseline`, `count` (0: one event drawn for the sizes only), `direction` (`heating`), `rate_K_per_min`, `mass_mg`, `events`; `T` (recorded temperatures, ascending; may differ per curve), `fine`, `baseline_parts` (callables summed), `noise_sd`, `noise_model`, `clean`, `noisy` (W/g, exo up); `shift`, `y_map` (the only way from W/g to plot units: wrap it at the layout stage), `line_kw`, `name`, `label`, `x`, `y`; after plotting `color`, `handle`; `extra`, `info`.
- Branches: `curve.add_branch(direction, events)` adds a second line of the curve (a return loop), a `Curve` with `branch` 1, 2, … and `parent`, its own events (not placed or lifted by the core), direction of recording and noise stream (`[seed, 10, i, b]`), and the curve's index, name, mass and rate. Unless a mutator sets them it takes the curve's grid, truth grid, baseline parts, noise size and model (at the curve stage) and `y_map` (at the layout stage); it is drawn after the curves in its curve's color. Its drawn events get label rows with `branch` = its number (0 for the curve itself), their truth on its direction, and pixel points named `(kind, curve, event, branch)`. `curve.lines` is the curve and its branches; the `truth` and `curve_built` callbacks run for branches too. `dscgen.scene.line_range(curve, y_of)` measures all those lines; the core placement uses their combined range. Signal-strength scales each line's event enthalpy along with its plotted signal.
- An event: `p` (the dict of `generator.draw_params`), `index`, `drawn`, `sign`, `shape(T, event)` (the generator's shape; wrap it by calling the old one), `wrappers`, `profile(T)` = sign · height · shape, then wrappers; `truth`, `plot_points`, `extra`, `info`. `kind`, `center`, `height` read `p`.
- Axes: `scene.register_axes(name, ax, panel=0, rows=True)` adds an axes to the drawing, from a `draw_axes` hook (a second y axis on the right sharing x: `axes["main"].twinx()`) or through `spec.make_figure(spec) -> (fig, {name: axes})` (a figure with several axes; `spec.axes_meta[name]` gives their `panel` and `rows`). A curve is on the axes of its first line (`LineSpec.axes`). Its rows carry that axes' limits, position, offset text, tick steps and box corners (named `("box_tl", name)` …), its `axis` name and `panel`; its points' `inside_box` is judged against that box. `scene.geometry["axes"]` holds every axes' geometry, panel and rows. Axes registered with `rows=False` (an axes whose curves are not plots of their own, such as one drawn inside another to show part of the plot again; `scene.add_inset(name, bounds)` makes one inside the main axes) carry no rows and no box of their own: the rows, their pixel points and box columns stay those of the main axes. Text styles and the text helpers (`axes=` name; corners taken per axes in `scene.texts.corners`) reach every axes.
- `scene.image` helpers change the raster and move every recorded point with it: `affine(matrix, size)` (a 2 × 3 forward map; `image.rotation(size, degrees)` gives the matrix and size of a rotation that keeps the whole picture), `resize(size)`, `pad(left, top, right, bottom)` (negative values cut), `crop(box)`, `text_band(side, height, text)` (a band with a centered text on a side). Image mutators declare `image_step` and run in the order of `IMAGE_STEPS`, which first puts the page together and then changes the whole picture: `caption` (a text added under the picture), `page text` (lines of text added beside it), `neighbour` (another picture added beside it), `footer` (a small line along an edge), `border` (a frame round everything), `margins` (white added or cut at the edges), `geometry` (the picture turned or stretched), `resolution` (its resolution lowered), `black-and-white`, `specks` (dots added), `jpeg` (the encoding; the `jpeg` mutator); by item number within a step, and those without a step last.
- `spec`: `figsize`, `dpi`, `rc`, `lines` (`LineSpec(curve, x, y, kw, axes)`, `curve=None` for decoration), `grid`, `legend`, `labelpad` (optional x/y distances in points), `xlabel`/`ylabel` (`Label(name, unit, exo)`), `title` (below). `image`: `transform(image_fn, point_fn)`, `format`, `save_kw`.
- `spec.exo` is an `ExoNote` built from fields at the layout stage: `exo_up`, `side` (`exo`, `endo`, `both`), `words` (spelling of each side), `form` (`word` up/down, `thin arrow`, `hollow arrow`, `sign`), `with_word`, `place` (`label`, `inside` a corner, `along` the y axis, `under` the x axis, `above` the y axis, `nowhere`), `corner`. The default gives the base label's ", exo up" or ", exo down". Arrows and signs follow the way the text runs: in a label read bottom to top, up is "→" or ">". A text written into `spec.ylabel.exo` by a mutator is kept as it is. Notes placed outside the label are texts of the group `other`. `Label.rotation` sets an axis label's rotation.
- Numbers (`dscgen/numbers.py`): `spec.numbers` (`NumberStyle`: `decimal_comma`, `minus`) is the style of every number on the plot; `scene.number(value, decimals)` writes a number for a text in it; `NumberStyle.format(value, spec)` writes one with a Python format spec, and `list_separator` (", ", or "; " with a decimal comma) separates numbers in a list. `spec.ticks["x"]`, `spec.ticks["y"]` (`TickChain`) hold `texts`, steps `f(text, value, last) -> text` applied to each formatted tick number of the main axes (`unit_after_last(unit)`; `last` marks the highest number inside the limits). With empty chains and no decimal comma matplotlib's own formatter stays; otherwise `TickFormatter` (matplotlib's `ScalarFormatter` through the chain) formats the numbers and the offset text. The numbers are those of the drawn data: an offset or a sign change of the printed numbers goes through a `y_map` wrapper at the layout stage (`old(v) + C`, `-old(v)`), so the limit columns and `event_y` stay the printed numbers; a sign change also inverts the axis (`spec.limits["y"].inverted`), so the drawing keeps its look.
- `spec.limits["x"]`, `spec.limits["y"]` (`AxisLimits`) are the limits of the main axes as data: `margins` (shares of the drawn data's range below and above, 0.05 each as matplotlib), `limits` (explicit low and high in plot units, `None` for "from the data and the margin"), `cut` (the sides, `low` or `high`, whose limit cuts into the data; it goes to the per-plot record), `inverted` (the axis runs the other way). Left at the defaults matplotlib scales the axes itself; changed, the renderer sets `resolve(low, high)` of the data drawn so far, after the `draw_curves` hooks. `resolve` with the defaults gives matplotlib's limits.
- `spec.names` is where curve names show: `legend` (the default: in the legend of the main axes when `spec.legend` is set, as the core's rules for several curves draw it; it lists every plotted line with a label, curve or decoration, on every axes, in the order of `spec.lines`; it is put on the last of the main axes' twins (axes on the same box, such as a right axis), if there is one, so no curve is drawn over it, at the same place in the box), `none`, `start` or `end` (a text at each named curve's start or end of recording, group `curve names`, in the curve's color), `custom` (the core draws none; a mutator draws them with the text helpers). Names are `curve.name`; `curve.label` is the legend's.
- `spec.title` is a `Title` built from fields at the layout stage: `masses` and `rates` of the curves in order, their `directions`, a `template` ("Sample mass {masses} mg, {direction} rate {rates} K/min"), `override` (the whole text) and `wrap`. One curve gives the base title; several give all masses, one rate if all are equal or all in order, and "heating", "cooling" or "heating/cooling". The renderer writes the numbers in `spec.numbers` (`title.text(numbers)`): masses as `str()` writes them, rates with `g`; with a decimal comma the lists are separated by "; " ("Sample mass 5,2; 7,1 mg"). With several curves (`wrap`) the drawn title breaks after a comma or a semicolon followed by a space into lines of at most 0.85 of the figure's width, before `tight_layout`; the drawn text is `scene.title_text` and goes to the record.
- Events reshaped by a mutator: `dscgen.shapes.peak_shape` is the generator's peak to the same floats, measured once per skew (about 0.3 ms for a new skew, 0.15 ms after, against 5–10 ms); `shapes.exponnorm_pdf(x, K)` is scipy's exponnorm pdf to the same floats without its per-call checks; `shapes.unit_peak(skew)` gives the measured unit shape (`top`, `height`, `width`, and `before`, `after`: the shares of the width at half height before and after the top; `shapes.half_widths(skew)` gives the last two). To reshape an event, a mutator saves `old = ev.shape` and calls `ev.wrap_shape(new_shape, reach_map)`, with `new_shape(T, e)` calling `old` and `reach_map((left, right))` mapping the old reach to the new one (a mirror swaps the sides, a stretch scales them): the reach then stays exact and fitting stays fast; without `reach_map` the new profile is measured on a grid, which is slow. `ev.reach` returns a function for the shape the event has when it is read; a reach set by `wrap_shape` or assigned is used while the shape and the number of `wrappers` stay as they were, and the profile is measured otherwise; `shapes.generator_reach(ev, level)` is the reach of the generator's own shapes.
- `dscgen.marks.mark_direction(ax, x, y, direction, kind="word" | "arrow", …)` marks how a curve or branch was recorded: the word at the curve's start (left end on heating, right end on cooling), or an arrow beside it pointing the way of recording.
- `scene.texts`: the drawing's texts by group, `axis labels`, `tick numbers`, `curve names`, `event texts`, `title`, `corner texts`, `other`. `style(group, **props)` sets Text properties (fontfamily, fontsize, fontweight, fontstyle, color) on every text of the group, applied before `tight_layout` and again before saving; `artists(group, curve=None, event=None, branch=None)` lists them on every axes, or only those that belong to a curve (and an event); `boxes(group, fig)` gives their boxes in figure fractions from a draw hook; `add(group, artist, curve=None, event=None, branch=None)` registers a text a mutator draws with the curve and event it belongs to (a `Curve` and an `Event` or their indices; a branch has its curve's index), and `owner(artist)` keeps the original `(curve index, event index)` pair; `owner_detail(artist)` adds the branch as its third value. Passing a Curve object preserves its branch; indices default to branch 0. `None` means no owner. Legend names belong to the curves of their lines, in the order of the legend. Helpers in `dscgen/texts.py` place texts and register them with their owners: `text_in_corner(scene, text, corner, curve=None, event=None)` (inside the axes, stacked, the corner marked taken; once the layout is final `scene.texts.separate` moves the corner's stack, as a whole, past a legend in that corner, whether the texts were placed before or after it), `free_corner(scene, rng)` (a corner not taken by the legend or a registered text, else any), `text_beside_event(scene, curve, event, text)` (on the side the event faces, `event_side`: above or below a peak's top, after a step's Tg point, as seen on the screen: an inverted y axis swaps above and below, an inverted x axis puts "after" on the left; stacked outward, each beyond the measured box of those before it, so vertical texts stack by their length; the group's style is set on the text before it is measured), `text_at_curve(scene, curve, text, "start" | "end")` (at the start or end of recording, inside the frame: from the end's x inward, above the end when it is in the lower half of the drawn data and below it in the upper half, on the screen, inverted axes included; stacked away from the end by measured boxes; after `tight_layout` the renderer calls `scene.texts.separate(fig)`, which moves each such text on, the same way, past the texts of its group placed before it, so names of curves ending close together do not overlap). `draw.event_plot_points(scene, curve, event)` gives an event's points in plot units from the layout stage on.
- A mutator draws with `m.draw(name)` (from its configured domain) or `m.rng`, recorded with `m.record`; values for one event or curve go `into=` it, so redrawn events leave no trace. `extra` dicts (plot, curve, event) fill label columns the mutator declares, each column from one of them only, or the row raises an error naming it; `info` dicts go only to the per-plot record.

## Base plot and several curves or events

All off, a plot is `cnn_reader/gen_data.make_one`'s: knobs from `default_rng([seed, 2])`, `generator.make_curve`, `render.sample_mass_mg`, `render.convert`, and `render.draw`'s calls in the same order. A narrowed knob is drawn again on its own stream, so the others keep their levels.

For several curves or events, curve 0 and its event 0 use the base draws. Each further event has its own stream. Events lie side by side with 5 K margins by default. If the widths cannot fit, [width selection](../docs/mutators/001-event-number.md) reserves the remaining events’ minimum reaches before each draw. Item 2 allows [partial overlap](../docs/mutators/002-event-gap.md). The window middle comes from the base event. Redrawing shapes keeps the event types.

Events lower than 1/5 of the highest drawn event are lifted to that threshold with their baseline and noise settings. Each curve takes the baseline and noise of its highest event. A single curve keeps the base look. With several curves the layout is overlaid, shifted by 0.4 or stacked by 1.05 of the widest range. Each curve has its own sample mass for the title and mW conversion. The layout stream supplies colors, names and the optional legend. A width mutator sets `rules.place_lone_event` so the same placement rules apply to a single event.

Right answers (`stages.truth_of`): the generator's constructions on each drawn event alone, on the 0.01 K grid; ΔH divides by the curve's heating rate. On a curve recorded on cooling (`direction = "cooling"`) the constructions run in the order of recording, from hot to cold: the onset is on the edge the recording meets first, the hot one, and a step is measured from its level at the hot end.

Layout applies axes locators after `tight_layout`, then optional `spec.labelpad`, then `draw_layout` callbacks. If labels or legends need more room, the renderer shrinks the frames along the affected dimensions and remeasures the contents on the original canvas. Limits, tick steps, font sizes and label distances stay fixed. It tries narrower margins before raising `PlotFailed`. Final hooks measure current inset boxes. `draw.add_decoration(ax, artist)` adds an artist without feeding autoscaling or layout. A mutator that intentionally expands limits must add its extents separately. Curve names are black unless a name style changes their color.

After all panels finish `draw_final` and styling, `readability.check_readability` checks the layout and PNG resolutions. For nearby boxes, Agg renders the visible lettering, backings and legend fields separately. No glyph may leave the canvas, share a pixel with another text or its backing, or enter another legend’s field or border. Adjacent glyph pixels sharing an edge also count when both have at least half coverage. The legend’s own letters, heading and names belong inside it. Empty space and annotation leaders do not count as lettering.

On contact, a corner stack or the default legend can slide within its corner, then both resolutions are checked again. Explicit legend locations stay fixed. An unresolved contact or cut glyph raises `PlotFailed` with the panel, labels, dpi and pixel coordinates measured from the lower left. This check precedes image processing and does not test curve readability.

`texts.text_box(artist, renderer)` measures current text and its frame, excluding an annotation's leader. Corner stacks use measured heights after styling, including table rows; event stacks distinguish branches. `scene.texts.keep_apart(group, artist, up)` registers a text for separation from earlier texts in its group. Event helpers in `event_texts.py` select across a curve's branches and make bounded room on the owning axes. If the required text cannot fit, generation records `PlotFailed`.

`marks.register_direction_mark(scene, line, artist)` records an artist in `line.direction_marks` and registers direction words as owned texts. Cooling, return-loop and direction-arrow use this registry to avoid duplicate marks. `marks.place_direction_words(scene, fig, words)` fits direction-arrow words near their recording starts after layout, clear of drawn lines and other texts; it raises `PlotFailed` when no position fits. Covered-point boxes include inset ticks and labels and text frames; a transparent twin on the main box does not cover the plot.

## Random streams

| Seed | Draws |
|:---|:---|
| `seed` | event 0 of curve 0, then the noise of curve 0 |
| `[seed, 1]`, `[seed, 2]` | mass; base knobs |
| `[seed, 3, k]` | knob k when narrowed |
| `[seed, 4, i]`, `[seed, 6, i]`, `[seed, 9, i]` | knobs, noise, mass of curve i ≥ 1 |
| `[seed, 5, i, j]` | event j of curve i (redraws of event 0 of curve 0) |
| `[seed, 7, i]`, `[seed, 8]` | event places; layout of several curves |
| `[seed, 100, s]`, `[seed, 101, s]` | values of a mutator with fixed stream ID `s` and whether it is applied (`random() < p`) |
| `[seed, 11, p, t]` | panel p ≥ 1 on its try t: its key, which takes the place of `seed` in every stream above for that panel |
| `[seed, 12, i]` | Conditional widths of curve i, one quantile per original event index and random draw order |

Each mutator has independent random streams. Its choices can affect the inputs and feasible ranges of later draws.
With a fixed config, seeds and environment, changing the worker count affects only `workers` in `run.json`.

## Outputs

Each successful seed writes one image at `<seed // 1000>/<seed>.png` or `.jpg`. Its relative path occurs
in exactly one of the following files, in seed order. The three text files contain one path per line.

| `image_route` | File | Selection |
|:---|:---|:---|
| `numeric` | `targets.jsonl` | At least one eligible target across all panels |
| `refusal` | `refusal.txt` | Uniform image, or event rows with neither eligible nor uncertain targets |
| `review` | `review.txt` | No eligible targets and some uncertainty, including an unverified trace on an event-free plot |
| `empty` | `empty.txt` | No event rows and a recorded trace contributing to more than one temperature column |

`failed.csv` records the seed and reason for each `PlotFailed`, including a panel that exhausted its retries.
Those seeds produce no images or labels. The generator reports the skipped count and raises if every seed fails.
It preserves the requested seed range without replacements. Parallel generation keeps at most `2 × workers`
jobs outstanding. Each file is renamed when complete. An interrupted run may leave finished images.

`config.yaml` contains the resolved config. The generator writes `run.json` last with the arguments, package
versions, commit, full [chain](TRANSITIONS.md) in `ordered_keys` and enabled subsequence in `mutators_on`.
The four `image_routes` counts plus `failed` sum to `n`. The actual calls after probability draws appear in
each panel's `applied_keys`.

### Numerical training and evaluation

Use the image pixels as input. Use `path` only to locate the file and join it to the private reference.
Each line of `targets.jsonl` holds `path` and an array of `panels`. Each panel contains `curves`, each curve
contains `branches` (including the original line), and each branch contains `events`. These arrays omit
empty groups and sort by the JSON of their retained values. Array positions carry no recording roles or
original indices. Each event contains only the fields returned by [`available_targets(row)`](visibility.py).

| Target | Value |
|:---|:---|
| `left`, `right`, `peak`, `tg` | Final pixel coordinates `[x, y]` of the respective boundary, peak or step midpoint |
| `left_C`, `right_C`, `peak_C`, `tg_C` | Temperatures in °C, including on plots labelled in K |
| `event_y` | Noise-free ordinate at the peak or step midpoint in plotted units |
| `dH` | Peak enthalpy in J/g |

Use only the supplied fields for numerical loss or scoring. Zero is a value. A missing field has no
supervision, and an omitted event supplies no negative example. For instance, a curve can retain its
peak pixel and temperature while the y scale is missing. Only `empty.txt` identifies event-free controls.

The [raster check](visibility_raster.py) replays the rendering and image effects, then compares the
decoded image with a rendering that hides one line. The [masks](visibility.py) check local contributions
along the projected stroke, recording limits, line breaks, clipping, covers and the required scale evidence
for each quantity. A missing tangent contact or interrupted slope needs review even when the baseline
intercept remains in frame. A peak can still be assessed on a connected stroke around the summit.
At a peak or step, resampling can move a pixel centre outside the temperature window within
the same edge column. In that case, one connected set of pixels sharing sides must span every
column, with support on both sides of the centre inside the window. It must include some of
the stroke at the measured, noisy centre. Its source pixels must belong to the window and
contribute on that branch, including before JPEG compression.
Even when every column has ink, two flanks can meet below an erased peak. To test for
loss at a peak or step, follow the noisy line from the cell at the target temperature
to the first new cell in each direction. All three source cells must contribute on that
branch. The check combines them with the pen footprint and requires at least two distinct
projected pixels. A single missing pixel or a natural gap between dashes cannot establish
loss on its own. If all direct contributions vanish, the check removes these source pixels
and repeats the image effects. A surviving contribution must change the same pixel before
and after compression. No contribution gives `missing_center_stroke`, and an unverified
replay gives `unverified_replay`. Both require review.
After a page crop (item 118), the check uses both the original point and the noisy stroke within
the retained part of the PNG. A rotation can put a cut point inside the final canvas (`inside_image`)
without restoring it (`outside_source`). A tangent intercept need not lie on the stroke.
After a reduction and enlargement, column counts and text extents use the reduced dimensions.

Temperatures use the x scale, `event_y` uses the y scale and `dH` needs both. Each required scale
needs two distinct printed tick values at different positions, its unit and any displayed offset.
The last x tick can supply the unit even if its number is incomplete (item 40).

For `dH`, a calibrated peak also needs an unambiguous printed scan rate and, for mW, a sample mass in mg.
Each value with its unit can come from its own title field or the corresponding label (items 86 and 87).
The value must preserve every digit of the parameter. Numbers in a sample name cannot supply a missing
field. Each additional label must match the format and owner recorded for that plot. The check hides the
letters and repeats the rendering with the backing in place. It also checks the title this way when
other ink extends beyond its lettering.

The raster check looks for surviving strokes of individual digits, signs, separators and unit symbols
at the positions used by the renderer. It checks the image before JPEG compression as well as the decoded
image and excludes the added specks. On a two-color scan (item 122), a shared pixel or a reduced minus
without a distinct edge can require a second comparison. When Agg reproduces the source pixels on the
same backing, the check removes just that glyph and replays the image effects. A contribution must then
change a pixel both before compression and after decoding.
For italic symbols (item 113), the check matches the rendered
text to the exact formatting applied to the title. A page crop (item 118) must keep each required
character inside the page before any rotation.
Losing part of a name or covering a single pixel inside a digit can leave the value usable.

Overlapping strokes and resampling can obscure which character contributed a pixel. These checks cannot
certify that digits are legible, that overlapping events can be separated or that a human can recover
each value to a given precision.

### Private reference

`plots.jsonl` preserves one record per image with its route, seed, config and image hashes, knobs, draws,
[rules](RULES.md), curves, events, truths, points, masks and geometry. `rate_K_per_min` holds one rate if
all curves share it and a list otherwise. Panel 0 is the top-level record. Multi-panel figures add `grid`
and further `panels` with their own `panel` and `tries`, sharing the figure's seed, path and image.
`labels.csv` preserves one row per drawn event on an axis with rows, including excluded targets.
Keep both references and all run metadata outside model inputs.

To check the numerical export against the reference, run this from the repository root with `folder`
set to the output directory. The check reads one plot at a time.

```python
import csv
import json
from itertools import groupby
from pathlib import Path
from dscgen.generate import target_record

folder = Path("sets/jpeg")
with (folder / "labels.csv").open(encoding="utf-8", newline="") as labels, \
     (folder / "targets.jsonl").open(encoding="utf-8") as targets:
    for path, rows in groupby(csv.DictReader(labels), key=lambda row: row["path"]):
        record = target_record(path, rows)
        if record is not None:
            assert next(targets) == json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
    assert next(targets, None) is None
```

In the reference, [boundaries](boundaries.py) follow recording order. On a peak the first is the
extrapolated onset and the second uses the same construction from the opposite edge. On a step one
tangent intersects both end levels. The final image assigns left and right by increasing pixel x before
masking. Equal x or a shared pixel column leaves the order unresolved.

### Reference columns

| Columns | Meaning |
|:---|:---|
| `seed`, `path`, `curve`, `n_curves`, `event_number`, `n_events` | plot, curve, index among drawn events of this line and respective counts |
| `event_index`, `event_direction`, `event_sign` | original event index, recording direction and signal sign |
| `start_C`, `end_C`, `boundary_order` | extrapolated temperatures in recording order and status of screen ordering |
| `left_*`, `right_*` | recording role, temperature, final pixel coordinates, bounds, cover and line-break flags for each screen side |
| `*_in_recording` | whether the temperature lies on the recorded interval |
| `image_route`, `*_state`, `*_reason`, `*_use` | image route and each target's state (`visible`, `hidden`, `review`, `na`), reason and eligibility |
| `layout`, `colors`, `legend`, `color`, `label` | several curves: placement used, color mode, legend; the curve's color and legend name |
| `noise`, `baseline`, `event`, `direction`, `convention`, `units`, `style`, `mass_mg` | knobs, event type, direction of recording, the curve's mass |
| `onset_C`, `peak_C`, `dH`, `tg_C`, `event_y`, `T_start_C` | right answers (°C, J/g); height of the noise-free curve at the peak or Tg, plot units; the window's start, its cold end, °C (also on cooling, where the recording starts at the hot end) |
| `xlim0` … `y_step` | axis limits, axes box (figure fractions), saved image size `W`, `H`, offset text, tick steps |
| `onset_*`, `peak_*`, `tg_*`, `box_tl_*` … `box_bl_*` | `_x`, `_y` in pixels of the final image, `_inside_box`, `_inside_image` |
| `onset_covered`, `peak_covered`, `tg_covered` | 1 when the point's pixel lies inside a box drawn over the plot (a legend, an axes without rows such as an inset, a registered text that is drawn), else 0. Empty for a point the event lacks. The renderer measures the boxes at the PNG export DPI after the final layout. The image stage moves their corners (`cover_tl_k` … `cover_bl_k`) with the other points. Like `inside_box`, the flag is judged on the final image. |
| `img_W`, `img_H` | final image size |
| `branch` | 0 for the curve itself, 1, 2, … for its branches |
| `rate_K_per_min` | heating rate of the row's curve (10 by default; ΔH divides by it) |
| `noise_sigma` | the curve's noise sd as the curve stage set it (`curve.noise_sd`), as a share of its highest event's height, both in W/g, rounded to 12 significant digits: 0.005, 0.02 or 0.05 for the `noise` levels; changes of plot units (`y_map`) do not change it |
| `axis`, `panel` | the axes the row's curve is drawn on (`main` by default) and its panel: in a figure with panels the panel's index (row by row), else the axes' `panel` (0); the limit, position, tick and box columns are that axes'. A panel's rows carry its own knobs, curves and layout, the figure's image size, and the label values set at the image stage |
| `x_unit`, `y_unit` | units drawn on the axes, from `scene.units` (`°C` or `K`; `mW`, `W/g` or what a mutator sets) |

Pixels: origin at the image's top-left corner, y down, continuous; a point at figure fractions (fx, fy) is at x = fx · W_f, y = H − fy · H_f, with W_f × H_f = figsize · dpi (Agg truncates the canvas to W × H). Peak and Tg lie on the noise-free curve, the onset on the curve without its event. Image changes map all points with them. `inside_box`: inside the four mapped corners; `inside_image`: 0 ≤ x < W, 0 ≤ y < H. Rows stay when points fall outside.

## Adding a mutator

Add `dscgen/mutators/<key with _>.py` (`MUTATOR = Mutator(number, key, stage, params, apply, _stream_id=s)`, optional `check`, `warn`, `columns`, `order`, `image_step`, `shared`), `protocol/mutators/NNN-key.yaml`, `docs/mutators/NNN-key.md` and `dscgen/tests/test_mut_<key with _>.py`. Choose an unused nonnegative integer for `s` and keep it fixed for that key across changes of item number. Update the expected registry size and item ranges in `test_config.py` and `test_transitions.py`. Run the [chain order check](TRANSITIONS.md). The doc is a title line such as "# 1 \`event-number\`: number of events", one short paragraph on how the mutator works naming its parameters, and one sentence on the right answers or label rows if it changes them.

Mutators import shared functions from the core, not from other mutators: `shapes.py` has peak roots and widths,
`temperature.py` checks physical temperature limits, `fitting.py` checks figure bounds, `constructions.py` selects
events and measures decoration geometry, `names.py` handles common naming and title space, and `zooms.py` samples and
places zoom views. A mutator's tests use the shared test helpers rather than importing another mutator's test file.

For shifted scalar ticks, `numbers.tick_precision(axis, style)` preserves their positions in the printed numbers,
including an axis offset, a decimal comma and a unit suffix. `TickFormatter.precision` sets decimal accuracy relative
to the tick step; leaving it unset keeps matplotlib's default formatting. Custom formatters keep their own rules.

## Tests

`python -X utf8 -m pytest dscgen/tests`. The core tests use test mutators from `helpers.py`; `test_base.py` checks the base plot against `render.draw` and gen_data's rows on 72 seeds.
