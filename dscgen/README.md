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
- `cfg.check(sample=0, first_seed=0, strict=False)` lists enabled mutators, values and domains. Configuration warnings consider only enabled mutators with `p > 0`. Entries with `p = 0` still appear as `NEVER APPLIED`. When at least three event mark mutators (items 79–83) are enabled with `p > 0`, the check gives one warning about space for labels. Which labels appear depends on the event type. For example, only peaks have heat labels.
- `cfg.check(sample=50, first_seed=1000)` makes 50 plots in memory from seed 1000. The dry run reports the share skipped by `PlotFailed` across all causes, the number retained with layout warnings, example reasons and the time per plot. `cfg.dry_run(50, first_seed=1000, strict=False)` returns just these lines.
- `MUTATORS`: key → mutator (`number`, `stage`, `params`, `describe()`), for scripts that enumerate combinations.
- `generate(cfg, n, first_seed, out_dir, workers=1, strict=False)` writes seeds `first_seed … first_seed + n − 1` to a new or empty folder. Seeds are 0 … 2³² − 1 (numpy would mix up larger ones).
- Run `python -X utf8 -m dscgen` with `generate CONFIG N FIRST_SEED OUT [--workers 8] [--strict]`, `check [CONFIG] [--sample 50] [--first-seed 1000] [--strict]`, [`geometry [CONFIG] [--sample N] [--first-seed S] [--details]`](#inspect-geometry) or `protocol` (the whole protocol, comments included, as one YAML file).

By default, `generate` saves a complete drawing with [layout warnings](#layout-warnings) if fitting or
contact checks still find a problem. Use `strict=True` or `--strict` to skip these figures as `PlotFailed`.
Both modes try the same placement changes within the configured choices. Pass `strict` by keyword.
Use the same setting for `cfg.check` or `check --sample`. A strict dry run counts flagged plots as
skipped and reports zero retained with warnings.

Some failures always raise `PlotFailed`, including events that cannot fit the recording window, text cut
by the canvas and an opaque zoom fragment hiding earlier text. `generate` skips these seeds in both modes.
Any other exception stops the run. A run in which every seed fails also raises `PlotFailed`.

For one plot in memory, use `scene = make_plot(cfg, seed, strict=False)` to match dataset generation.
`scene.layout_warnings` covers every panel. With `strict=True` the first warning raises `PlotFailed`
after the layout checks. `make_plot(cfg, seed)` defaults to `strict=None`. It raises `PlotFailed` for
failed fit checks, skips the final contact analysis and leaves `scene.layout_warnings` at `None`.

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

## Inspect geometry

```sh
python -X utf8 -m dscgen geometry chosen.yaml --sample 50 --first-seed 1000
python -X utf8 -m dscgen geometry chosen.yaml --first-seed 1007 --details
```

With no config the command uses the protocol. Defaults are one seed starting at 0. Use the same config and seed
range to compare layouts. Each seed runs once with its configured keys and probabilities, including the usual
panel retries. Inspection stops before encoding and image processing, writes only to stdout and leaves dataset
selection unchanged. Exit status is 1 after all reports if any scene has an error, 0 for warnings or success.
An `ok` status covers geometry only. Image operations such as rotation and JPEG compression remain untested.

The command uses `inspect_geometry(cfg, seed, strict=None)`. It reports contacts under the same fit
checks as `make_plot(cfg, seed)` and omits `layout_warnings`. To reproduce dataset decisions, pass `strict=False` or
`strict=True` to the Python function. Both include `layout_warnings` and preserve each contact's severity.
An unresolved layout warning gives the figure status `warning` for `strict=False` and `error`
with `plot_failure` set for `strict=True`. Any other `PlotFailed` also appears as `error` with its reason.
Use `layout_warnings` to identify flagged figures. A mutator notice alone can give status `warning`.

The JSON summary gives `requested` keys, `n`, `first_seed`, `last_seed` and scene `counts`. Each figure contributes
once to its highest status (`error`, `warning` or `ok`). Overlapping counts track an actual `plot_failure` in the
inspected stages, accepted readability moves (`adjusted`), panel retries (`retried`) and explicit mutator `notices`.
`rules` groups contacts by rule and severity, `notices` by key and reason. Each row counts affected scenes once
across objects, panels and resolutions. Rerun an `example_seed` or a seed from `examples` with `--details`.

`--details` prints one JSON line per seed from `dscgen.inspect_geometry(cfg, seed)`. The summary field `mutators`
counts scenes per requested key using only the retained `panels` and the figure's `deferred` image keys.
Panel calls (`applied` in details, `called` in the summary) include calls with no visible effect. A key can run
on one panel and be `skipped` by `p` on another. Calls still due at failure are `pending`. Failed attempts at
additional panels contribute only their panel number, attempt and reason to `panel_failures`. Each panel records
its draws in `values`. An early `PlotFailed` can leave `checks` empty.

`adjustments` lists net shifts during the [final readability and placement checks](#final-label-placement).
Each entry gives the panel, axes, `kind` and `shift_pt` in points, positive right and up. The `label` is the displayed
text for `name`, `rate` and `event`, the chosen corner for a whole `corner` stack and null for a `legend`.
Earlier fitting and rejected moves do not appear in this list.

Each check measures the same layout at a distinct layout or output DPI. Its `objects` identify the panel, axes,
parent and known curve, branch and event. Object `keys` list known mutator associations and can be empty when
ownership is unknown. They do not establish the cause of a contact. Contact `a` and `b` index this check's objects
(`b` is null at the canvas edge). Coordinates are pixels from the top left, right and down. `box` gives candidate
bounds [left, top, right, bottom], `point` a witness pixel and optional `pixels` the overlap count.
The checks compare masks before compositing. A curve can overlap both the legend field (`legend-curve`) and
its lettering (`text-curve`) even when an opaque legend hides those pixels in the final plot.

- In the command's report, errors include text outside the canvas and text touching other text, its backing,
  a table frame, another legend's reserved field or a legend sample. A `PlotFailed` retains its reason.
- Warnings flag a movable [`auto` legend](../docs/mutators/072-legend-place.md) over strokes or markers,
  or an explicit notice of a skipped or overridden effect. Examples include `strips` overriding
  `curve-spacing` on screen, `grid-style` without visible
  grid lines and `event-arrow` with a target outside the axes. The last notice identifies `curve`, `branch` and `event`.
- Informational contacts include text against curves, markers, lines, arrows, ticks, spines or fills,
  default or fixed legends over strokes and insets covering other content. A figure with status `ok` in
  this report can still have contacts that flag a dataset image. The checks exclude
  grid lines, crossings between strokes, markers on their line, a label's own leader and an inset's own contents.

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

### Final label placement

After all panels finish `draw_final` and styling, `readability.check_readability` checks the layout and PNG resolutions. For nearby boxes, Agg renders the visible lettering, backings and legend fields separately. A glyph outside the canvas raises `PlotFailed`. A shared pixel with another text, its backing, a table frame or another legend’s field or border counts as a collision. Adjacent glyph pixels sharing an edge also count when both have at least half coverage. The legend’s own letters, heading and names belong inside it. Empty space and annotation leaders do not count as lettering.

To resolve a text collision, a corner stack or a movable legend can slide within its corner.
Explicit legend locations stay fixed. The renderer then tries vertical shifts of the endpoint names,
letters and rates involved. If a collision remains, its panels keep their positions and the other panels
continue through placement. The `text-collision` reason gives the labels, dpi and pixel coordinates
measured from the lower left.

The renderer also tries to clear lines, markers, ticks, spines, arrows and fixed patches.
The [final pass](placement.py) considers whole corner stacks and eligible `auto` legends first, then
[event labels](../docs/mutators/079-event-temperature.md), then [endpoint names and letters](../docs/mutators/067-name-place.md)
together with [per-curve rates](../docs/mutators/087-rate-text.md). It keeps the data anchors, curves and axes
fixed and rechecks trial moves at both resolutions. If no move passes, the previous placement stands.
The search is limited and can leave overlaps. Use [geometry inspection](#inspect-geometry) to see remaining contacts
before image processing.

In every legend, `draw.draw_names` caps [marker](../docs/mutators/066-markers.md) sizes at the legend's initial font size (8 pt) and [line widths](../docs/mutators/065-curve-thickness.md) at half that size (4 pt). The curves keep their original markers and line widths. Styling the names later leaves the sample sizes unchanged.

Use `cfg.set("legend-place", on=True, place="auto")` to try to keep the legend off the curves inside the frame. If no candidate is clear, the legend keeps its position. See [legend placement](../docs/mutators/072-legend-place.md) for the other modes and the default selection.

`texts.text_box(artist, renderer)` measures current text and its frame, excluding an annotation's leader. Corner stacks use measured heights after styling, including table rows. Event stacks distinguish branches. `scene.texts.keep_apart(group, artist, up)` registers a text for separation from earlier texts in its group. Event helpers in `event_texts.py` select across a curve's branches and make bounded room on the owning axes. The [event fit](DEPENDENCIES.md#event-label-placement) can retry a permitted format or move a legend or results table.

`marks.register_direction_mark(scene, line, artist)` records an artist in `line.direction_marks` and registers direction words as owned texts. Cooling, return-loop and direction-arrow use this registry to avoid duplicate marks. If the search for clear positions fails, dataset generation tries whole words near the visible starts, favouring separate rows and proximity to the correct branch. A word too large for its frame or a missing visible line segment still raises `PlotFailed`.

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

Each successful seed writes one image at `<seed // 1000>/<seed>.png` or `.jpg`. Its relative `path`
links the record in `plots.jsonl` to any event rows in `labels.csv`. Both files follow seed order.

`failed.csv` records the seed and reason for each `PlotFailed`, including a panel that exhausted its retries.
Those seeds produce no images or labels. The generator reports the skipped count and raises if every seed fails.
It preserves the requested seed range without replacements. Parallel generation keeps at most `2 × workers`
jobs outstanding. Each file is renamed when complete. An interrupted run may leave finished images.

`config.yaml` contains the resolved config. The generator writes `run.json` last with the arguments, package
versions, commit, full [chain](TRANSITIONS.md) in `ordered_keys` and enabled subsequence in `mutators_on`.
`written` counts images and `failed` counts skipped seeds. Their sum is `n`. `strict` records the selection
mode. `warned` counts saved images with at least one layout warning, a subset of `written` and zero in
strict mode. Each panel lists the actual calls after probability draws in `applied_keys`.

### Layout warnings

The top-level `layout_warnings` in `plots.jsonl` is an empty list for a checked image with no warnings.
Every warning has a zero-based `panel`, a `code` and a `reason`. A single issue flags the whole figure.
Every row of that image in `labels.csv` has `layout_warning` equal to 1, otherwise 0. For a scene made
with `strict=None`, the record and row helpers return `None` for these fields.

- [`event-fit`](../docs/mutators/079-event-temperature.md), [`direction-fit`](../docs/mutators/084-direction-arrow.md),
  [`name-frame`](../docs/mutators/067-name-place.md) and [`zoom-arrow`](../docs/mutators/101-zoom-fragment.md)
  identify missed placement constraints. A fallback can miss the required clearance or extend beyond
  the axes even with no shared pixels.
- `text-collision` includes the underlying `rule`. The [final check](layout_quality.py) keeps the first
  contact per panel and rule across both resolutions, skipping a rule already reported for that collision.
  It flags text against other lettering, backings, frames, legends and samples, curves, markers,
  lines, arrows, ticks, spines or fills. A movable `auto` legend over a stroke or marker also counts.
  These contact records use the rule as `code` (for example `text-curve`) and add `dpi`, `point` in
  pixels from the top left, and object indices `a` and `b` in the matching [geometry check](#inspect-geometry).

Checks compare layers before compositing. Even one faint shared pixel or a curve hidden by an opaque
backing can flag an image. Stroke crossings, grid lines, markers on their own curve, a label's own
leader and inset coverage alone do not flag it. Default and fixed legend fields can cover data.
The checks cannot guarantee readability or detect later image effects such as cropping, reduced
resolution, specks and JPEG artefacts.

Filter by image path to include plots with no drawn events. This selects the images and corresponding
event rows with no layout warnings.

```python
import csv
import json
from pathlib import Path

folder = Path("sets/jpeg")
with (folder / "plots.jsonl").open(encoding="utf-8") as plots:
    paths = {p["path"] for p in map(json.loads, plots) if p["layout_warnings"] == []}
with (folder / "labels.csv").open(encoding="utf-8", newline="") as labels:
    rows = [r for r in csv.DictReader(labels) if r["path"] in paths]
```

### Labels and plot records

`labels.csv` has one row per drawn event on an axis with `rows=True`. Each row keeps all defined values,
including zeros, covered points and coordinates outside the image. A missing scale or a break in
the line leaves the values intact. For a point outside the recording, the temperature stays in °C
and the pixel columns are empty.

The [boundaries](boundaries.py) of a peak use the extrapolated onset construction from both edges.
On a step one tangent intersects both end levels.
`start_C` and `end_C` follow recording order. `left_*` and `right_*` follow increasing x in the final
image and stay empty if the order is unknown or both points share a pixel column.

`plots.jsonl` has one record per image, including images with no event rows. It preserves all curves
and branches, even those with `"n_events": 0`. An event used only to set sizes has `"drawn": false`
and no label row. Each record includes the seed, config and image hashes, knobs, draws,
[rules](RULES.md), events, truths, points and geometry. `rate_K_per_min` holds one rate if
all curves share it and a list otherwise. Panel 0 is the top-level record. Multi-panel figures add `grid`
and further `panels` with their own `panel` and `tries`, sharing the figure's seed, path and image.

To check the number of event rows for each image, run this from the repository root with `folder`
set to the output directory.

```python
import csv
import json
from pathlib import Path

folder = Path("sets/jpeg")
run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
written = 0
with (folder / "plots.jsonl").open(encoding="utf-8") as plots, \
     (folder / "labels.csv").open(encoding="utf-8", newline="") as labels:
    rows = csv.DictReader(labels)
    for plot in map(json.loads, plots):
        written += 1
        count = sum(line["n_events"]
                    for panel in [plot, *plot.get("panels", [])]
                    for curve in panel["curves"]
                    for line in [curve, *curve["branches"]]
                    if panel["geometry"]["axes"][line["axis"]]["rows"])
        for _ in range(count):
            assert next(rows)["path"] == plot["path"]
    assert next(rows, None) is None
assert written == run["written"] and written + run["failed"] == run["n"]
```

### Reference columns

| Columns | Meaning |
|:---|:---|
| `seed`, `path`, `curve`, `n_curves`, `event_number`, `n_events` | plot, curve, index among drawn events of this line and respective counts |
| `layout_warning` | 1 if any panel has a [layout warning](#layout-warnings), 0 otherwise |
| `event_index`, `event_direction`, `event_sign` | original event index, direction of the thermal effect (`endo` or `exo`) and signal sign |
| `start_*`, `end_*` | extrapolated temperatures in °C, final pixel coordinates, bounds, cover and line-break flags in recording order |
| `boundary_order` | status of screen ordering |
| `left_*`, `right_*` | recording role and the same boundary values by screen side when ordered |
| `*_in_recording` | whether the temperature lies on the recorded interval |
| `layout`, `colors`, `legend`, `color`, `label` | several curves: placement used, color mode, legend; the curve's color and legend name |
| `noise`, `baseline`, `event`, `direction`, `convention`, `units`, `style`, `mass_mg` | knobs, event type, direction of recording (`heating` or `cooling`), the curve's mass |
| `onset_C`, `peak_C`, `dH`, `tg_C`, `event_y`, `T_start_C` | right answers (°C, J/g); height of the noise-free curve at the peak or Tg, plot units; the window's start, its cold end, °C (also on cooling, where the recording starts at the hot end) |
| `area_px2`, `area_frac`, `area_axes_frac` | full area of one isolated peak in final square pixels, as a fraction of the final image and as a fraction of the event's axes box. Empty for glass transitions. |
| `*_hidden` | True for an opaque foreground block, a break in the curve, a point outside the recording, axes or image, an unavailable measurement or a uniform image. Empty for inapplicable points and undefined boundaries. |
| `xlim0` … `y_step` | axis limits, axes box (figure fractions), saved image size `W`, `H`, offset text, tick steps |
| `onset_*`, `peak_*`, `tg_*`, `box_tl_*` … `box_bl_*` | `_x`, `_y` in pixels of the final image, `_inside_box`, `_inside_image` |
| `onset_covered`, `peak_covered`, `tg_covered` | 1 when the point's pixel lies inside a box drawn over the plot (a legend, an axes without rows such as an inset, a registered text that is drawn), else 0. Empty for a point the event lacks. Boxes include inset ticks and labels and text frames. A transparent twin on the main box does not cover the plot. The renderer measures the boxes at the PNG export DPI after the final layout. The image stage moves their corners (`cover_tl_k` … `cover_bl_k`) with the other points. Like `inside_box`, the flag is judged on the final image. |
| `img_W`, `img_H` | final image size |
| `branch` | 0 for the curve itself, 1, 2, … for its branches |
| `rate_K_per_min` | heating rate of the row's curve (10 by default; ΔH divides by it) |
| `noise_sigma` | the curve's noise sd as the curve stage set it (`curve.noise_sd`), as a share of its highest event's height, both in W/g, rounded to 12 significant digits: 0.005, 0.02 or 0.05 for the `noise` levels; changes of plot units (`y_map`) do not change it |
| `axis`, `panel` | the axes the row's curve is drawn on (`main` by default) and its panel: in a figure with panels the panel's index (row by row), else the axes' `panel` (0); the limit, position, tick and box columns are that axes'. A panel's rows carry its own knobs, curves and layout, the figure's image size, and the label values set at the image stage |
| `x_unit`, `y_unit` | units drawn on the axes, from `scene.units` (`°C` or `K`; `mW`, `W/g` or what a mutator sets) |

Pixels: origin at the image's top-left corner, y down, continuous; a point at figure fractions (fx, fy) is at x = fx · W_f, y = H − fy · H_f, with W_f × H_f = figsize · dpi (Agg truncates the canvas to W × H). Peak and Tg lie on the noise-free curve, the onset on the curve without its event. Image changes map all points with them. `inside_box`: inside the four mapped corners; `inside_image`: 0 ≤ x < W, 0 ≤ y < H. Rows stay when points fall outside.

### Event appearances

`plots.jsonl` stores the complete event references independently of which rows
are exported to CSV. Each panel keeps its sampled `curves` and a separate
`appearances` list for calculated curves, zoom panels, insets and magnified
fragments. A repeated view includes events whose centers lie in its limits.
The view has its own axes, pixel coordinates, area scales and point visibility.
Endpoints can lie outside the view. Decorations on the source line remain
in the source record. A different physical quantity in an inset has no DSC targets.

Each drawn event has a `provenance` object. Use the figure's `scene_id` together
with `event_id` to identify a signal event. The latter encodes the signal,
source panel, source curve, branch and event index. Repeated views share this
identifier. A calculated event has a distinct ID and a `derived_from` link to
the measured event. Its `info.calculated-curve` records the height factor and
shift in K. The generator recomputes the center, tangent intersections and
integral from the shifted, scaled profile. A step has no peak integral.

| Field | Values |
| --- | --- |
| `image.appearances` | `dsc-appearances-v1` |
| `image.table` | `measured` for the default benchmark CSV, `all` for the visual CSV |
| `provenance.signal` | `measured`, `calculated` |
| `provenance.view` | `original`, `zoom-panel`, `inset`, `zoom-fragment` |

Use the same selector for the record and table of a rendered scene.
The selector sets the table descriptor in the JSON. Both modes retain the
same reference data, including hidden points.

```python
from dscgen import MUTATORS, labels

record = labels.record(scene, path, include_appearances=True)
rows = labels.rows(scene, path, labels.columns(MUTATORS), include_appearances=True)
```

In the visual table, additional curves have indices starting at `n_curves`
within their panel. That count still describes the sampled curves. Join a row
to its occurrence by panel, curve, branch and event index within the figure.
The axes flag `rows` controls the default benchmark CSV.

### Point visibility

The JSON field `image.visibility` identifies the rule as `opaque-blocks-v1`.
Each applicable point has one visibility decision, `hidden`, in the event
reference, point list and corresponding CSV column. A hidden point keeps its
coordinates and truth. A missing tangent has no target. A temperature outside
the recorded interval of its own curve can have a value but no pixel.

A second Agg draw at export DPI tests each foreground fill separately at the
pixel containing the point (floor on both axes). The curve or its peak marker
must precede the fill in draw order. Only fully opaque interiors of axes,
insets, zoom backgrounds, legend frames and registered solid blocks can hide
points. The test respects clipping and rounded corners. A new mutator that adds
a large solid obstacle can mark its patch with `gid="dscgen-opaque-block"`.
Lines, other curves, borders, hatches, symbols, text, small specks and translucent
faces leave the point visible. The geometric `covered` field includes enclosing
boxes for layout diagnostics and has no effect on `hidden`.

Rotation and resizing carry the decision with the coordinate. The generator
also checks the curve's recording, breaks, axes, image bounds and uniform images.
This is a pointwise geometric criterion.
It cannot establish contrast after resampling, binarization or JPEG compression,
or whether enough of the surrounding profile is visible to infer a tangent or area.

### Peak areas

The three area columns also appear in each drawn event's `reference` in `plots.jsonl`.
Glass transitions have JSON nulls. The generator integrates the absolute isolated peak on
the same fine grid used for ΔH. It includes the tails on this grid, including parts hidden
by other curves, labels, line breaks or cropping. The tangent intersections do not limit
the integral. A sufficiently tight crop can give a fraction greater than one.

The integral in W/g × K is multiplied by the absolute slope of the line's display map.
This accounts for mass where applicable, vertical units and signal scaling. The result
divided by the absolute product of the two axis spans is `area_axes_frac`. Multiplying
by the absolute determinant of the final edges TL→TR and TL→BL gives `area_px2`.
Dividing by `img_W * img_H` gives `area_frac`. Each line uses its own panel and axes.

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
