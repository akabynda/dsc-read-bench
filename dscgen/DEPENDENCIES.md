# Mutator dependencies

Use the [index](#stage-and-hook-index) to find a key, then check the arrows for the operation you are changing.
A bare key means its `apply` call. A suffix names a callback, so `cooling.event_drawn` means the call to
`to_cooling` on a newly drawn event. An arrow requires the left operation to precede the right **when both
act on the indicated resource**. The label names that resource. Each mutator remains optional. A missing
arrow makes no claim about independence. The graphs cover selected contracts, including competing writers
with a specified winner.

[Pipeline](pipeline.py) calls prepare, the selected mutators and execute for each stage.
[Mutator.run_order](mutator.py) gives the full order of `apply` calls by stage, image step, explicit
`order` (defaulting to item number), then item number. A stream ID never sets priority.
[Scene.fire](scene.py) calls a snapshot of the callbacks in **registration order**. Registering a function
and reading its inputs can happen in different stages. See [Stages and hooks](README.md#stages-and-hooks).

## Plot and events

```mermaid
flowchart TD
    curve-count -->|curves| event-number
    panels -->|grid| zoom-panel
    cooling -->|direction| step-overshoot.event_drawn
    step-overshoot.event_drawn -->|bell parameters| step-overshoot.curve_prepared
    scan-rate.events_placed -->|event height| return-loop.events_placed
```

[plot_execute](stages.py) creates the curves whose counts [event-number](mutators/event_number.py)
sets. [zoom-panel](mutators/zoom_panel.py) skips a multi-cell grid. Panel 0 supplies the grid, each panel
runs through draw setup, and the figure has one image stage.

[cooling](mutators/cooling.py) sets direction during `apply` even though its event callback runs late.
[step-overshoot](mutators/step_overshoot.py) samples a bell only for a drawn heating step and attaches it
during preparation of the parent curve. Branches drop inherited bells. [scan-rate](mutators/scan_rate.py)
scales heights after placement and lifting, before [back_event](mutators/return_loop.py) copies the parameters.

```mermaid
flowchart TD
    peak-width.event_drawn -->|base width| range-width.event_drawn
    step-width.event_drawn -->|base width| range-width.event_drawn
    peak-skew.event_drawn -->|heating profile| cooling.event_drawn
    peak-foot-left.event_drawn -->|heating profile| cooling.event_drawn
    cooling.event_drawn -->|peak reach| return-loop.event_drawn
    peak-skew.event_drawn -->|peak reach| return-loop.event_drawn
    peak-foot-left.event_drawn -->|peak reach| return-loop.event_drawn
```

On every draw or redraw, [range-width](mutators/range_width.py) scales the applicable width from the
100 K frame. [to_cooling](mutators/cooling.py) mirrors a cooling peak, then
[reserve_mirror](mutators/return_loop.py) reserves the larger reach on both sides. The latter must see
the reshaped peak even when cooling is off. Both last mutators have infinite priority values, so the
tie matters. [peak-foot-left](mutators/peak_foot_left.py) runs before [peak-skew](mutators/peak_skew.py)
for its tabulated path. Their documented commutation gives no required edge between them.

## Curve

```mermaid
flowchart LR
    noise-grain -->|noise model| noise-along
    record-step -->|recording grid| curve-left-end
```

[record-step](mutators/record_step.py) replaces the recording grid. [curve-left-end](mutators/curve_left_end.py)
slices that grid, leaving the truth grid intact. [build_curve](stages.py) evaluates the noise model on
the resulting temperatures. A wrapper installed earlier can therefore read the shortened grid.

A pure-function check can isolate the composition. For a fixed white-noise array and explicit parameters,
compare `smooth_keeping_sd(white, sigma) * envelope(...)` with smoothing the already modulated array.
Only the first expression implements [noise-grain](mutators/noise_grain.py) inside
[noise-along](mutators/noise_along.py). Keep RNG draws, recording and assignment to `c.noise_model`
outside that calculation. See [test_grain_sits_under_the_change_along_the_curve](tests/test_mut_noise_grain.py).

## Layout

```mermaid
flowchart TD
    curve-spacing -->|placement rule| strips
    curve-spacing -->|placement rule| y-offset
    strips -->|placement rule| y-offset
    curve-spacing -->|placement rule| y-sign
    strips -->|placement rule| y-sign
    signal-strength -->|scaled map| y-offset
    y-unit -->|plot units| y-offset
    y-offset -->|offset map| y-sign
```

With several curves, [strips](mutators/strips.py) replaces [curve-spacing](mutators/curve_spacing.py).
Both [y-offset](mutators/y_offset.py) and [y-sign](mutators/y_sign.py) wrap the selected placement rule.
[layout_execute](stages.py) then runs placement before the changes to the maps. A single curve changes
immediately, so the offset needs the scaled map and final units already in place. The sign acts on the
sum of the mapped value and the offset. See [offset tests](tests/test_mut_y_offset.py) and
[sign tests](tests/test_mut_y_sign.py).

```mermaid
flowchart TD
    right-scale.layout_done -->|line ownership| strips.layout_done
    right-scale.draw_axes -->|right axes| line-breaks.draw_axes
    line-breaks.layout_done -->|cut samples| markers.layout_done
    name-text -->|curve names| name-place.layout_done
    name-results.draw_axes -->|legend entries| legend-place.draw_axes
```

- [strips](mutators/strips.py) reclaims every curve on multi-curve plots. [right-scale](mutators/right_scale.py)
  creates an axis only if it still owns lines. With a right axis, [line-breaks](mutators/line_breaks.py)
  needs it to pin the uncut limits. [markers](mutators/markers.py) indexes the cut line.
- [name-place](mutators/name_place.py) synchronizes names after layout. [name-results](mutators/name_results.py)
  can append a result before [legend-place](mutators/legend_place.py) measures columns for a legend below.
- **Lost breaks on a unit change.** [line-breaks](mutators/line_breaks.py) converts gaps at `apply`
  before [x-unit](mutators/x_unit.py) can switch between °C and K. At `layout_done` the cut uses
  the old coordinates on lines in the final unit. In either direction the break can disappear,
  the line can extend beyond its recorded range and a peak flagged as inside a gap can remain visible.
  Compare the actual cuts with the recorded `gaps_C` converted to the final unit. This can happen
  in generator order. The order checker cannot infer the units of a captured array.

## Draw

```mermaid
flowchart TD
    direction-arrow.draw_curves -->|line marks| cooling.draw_labels
    direction-arrow.draw_curves -->|line marks| return-loop.draw_labels
    tick-step.draw_labels -->|major locator| tick-start.draw_labels
    tick-step.axes_ready -->|major locator| tick-start.axes_ready
    grid-lines.draw_final -->|visible grid| grid-style.draw_final
```

[Direction marks](marks.py) belong to individual lines. An explicit mark blocks the fallback word
on that line, even though the fallback mutators run in the events stage. [return-loop](mutators/return_loop.py)
registers its `draw_labels` hook from `layout_done`.

[tick-start](mutators/tick_start.py) wraps the major locator installed by [tick-step](mutators/tick_step.py)
on eligible shared-axis groups. [Scene.on_axes_ready](scene.py) registers both callbacks for existing axes
and late axes. [inset](mutators/inset.py) and [inset-other](mutators/inset_other.py) register placement
during `draw_curves`, then fire `axes_ready` inside `draw_labels` after filling an inset and before measuring it.
[grid-style](mutators/grid_style.py) restyles only visible grids after [grid-lines](mutators/grid_lines.py)
has reset them. See [late axes](tests/test_late_axes_ticks.py) and [branch tests](tests/test_branch_integration.py).

## Image

```mermaid
flowchart LR
    footer -->|page content| outer-border
    outer-border -->|framed page| page-margins
    dpi -->|resampled pixels| two-color
    two-color -->|binary image| specks
```

[Image steps](mutator.py) put the footer inside the frame and allow margins to crop it. Resampling
precedes thresholding, and [specks](mutators/specks.py) can add greys afterwards. Rotation and stretch
share the geometry step. They currently run in that order and can produce different pixels if reversed.
[ImageState](image.py) moves the figure's points along with the pixels. [jpeg](mutators/jpeg.py) sets
the encoder options and [pipeline](pipeline.py) encodes after the entire image stage.

## Stage and hook index

Each key appears once, grouped by `apply` stage and the set of possible registrations in its source.
A dash means no hook registration in `apply`. A mutator can still install a rule, map or noise model.
An entry includes conditional and nested registrations. It does not imply a call on every plot.

| Stage | Hooks | Keys |
|:---|:---|:---|
| plot | - | curve-count, panels |
| events | - | event-number, event-gap, event-shift, height-ratio |
| events | event_drawn | peak-width, step-width, peak-foot-left, peak-skew |
| events | event_drawn, curve_prepared | step-overshoot |
| events | event_drawn, events_placed, draw_final | range-width |
| events | events_placed, draw_final | range-place |
| events | events_placed | scan-rate |
| events | event_drawn, events_placed, draw_labels, draw_final | cooling |
| events | event_drawn, events_placed, curve_prepared, layout_done, draw_labels, draw_final | return-loop |
| curve | - | base-slope, base-bend, base-wander, base-level, base-kink, start-hook, jump, noise-level, noise-grain, noise-along, record-step |
| curve | draw_curves | curve-left-end |
| layout | draw_labels | decimal-sign |
| layout | layout_done, draw_axes, draw_curves, draw_labels | right-scale, strips |
| layout | - | signal-strength, x-unit, y-unit, curve-spacing, curve-colors, curve-dash, curve-thickness, name-text, y-offset, y-sign |
| layout | layout_done, draw_axes | line-breaks |
| layout | layout_done | markers |
| layout | layout_done, draw_curves, draw_labels, draw_final | name-place |
| layout | draw_axes | name-results |
| layout | draw_axes, draw_curves, draw_labels, draw_final | names-heading |
| layout | draw_axes, draw_curves, draw_labels, draw_layout, draw_final | legend-place |
| layout | draw_axes, draw_curves | legend-frame |
| draw | - | calculated-curve, y-name, x-name, y-title-visible, unit-separator, title-distance, y-margin, cut-tip, exo-visible, exo-side, exo-spelling, exo-arrow, plot-title-visible, font-family, font-weight, letter-case |
| draw | draw_axes, draw_curves, draw_labels | second-quantity |
| draw | draw_labels | title-along, y-title-turn, axis-line-place, zoom-panel, panel-letter |
| draw | draw_final | axis-text-color, x-margin, name-color, tangent, peak-line, peak-limits, top-mark, vertical-line, horizontal-line, area-hatch, frame-sides, axis-thickness, axis-color, grid-lines, grid-style, font-size, proportions |
| draw | draw_labels, draw_final | text-backing, italic |
| draw | draw_curves, draw_labels, draw_final | event-temperature, event-heat, event-word, event-letter, direction-arrow |
| draw | draw_curves, draw_final | event-arrow, result-block |
| draw | draw_curves | mass-text, rate-text, region-mark |
| draw | draw_curves, draw_labels | sample-name, inset, inset-other, zoom-fragment |
| draw | draw_labels, axes_ready | unit-at-end, y-numbers, tick-step, tick-start, minor-ticks, tick-direction, tick-sides, tick-length |
| image | - | caption, page-text, neighbour, footer, outer-border, page-margins, rotation, stretch, dpi, two-color, specks, jpeg |

## Check a change

Run `python -X utf8 -m pytest -q dscgen/tests/test_mutator_graph.py` from the repository root.
When adding a key, update the index. For a required dependency, add one `source -->|resource| target`
line to a diagram and cite the code that consumes the value or resolves the conflict.

The [test](tests/test_mutator_graph.py) parses the index and arrows, checks names, registrations,
cycles and precedence, and injects bad orders. It models one panel and one firing at a time.
`curve_prepared` refers to the parent here. Branch preparation recurs inside curve execution.
`axes_ready` is compared only within one firing. Same-hook order is checked only for callbacks
registered directly by `apply`. The test cannot establish which conditions hold, infer missing
dependencies, verify resource labels or prove that samples, points and pixels agree.
