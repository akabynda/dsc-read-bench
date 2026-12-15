# Mutator order and timing

Every mutator is optional. [The chain](chain.py) orders all `apply` calls by [Mutator.run_order](mutator.py).
Stage comes first, then image step (unspecified last), priority (`order` or the item number) and item number.
The last field is unique, including for the two infinite priorities 027 and 028. Stream IDs only seed draws.
The [chain viewer](TRANSITIONS.md) shows every position and its neighbours. If the preceding item is off,
the closest earlier active step precedes the current one. The first active step takes the core defaults.
A stage with no active steps still runs its core and may fire earlier registrations.

[Pipeline](pipeline.py) prepares each stage, runs the selected calls and executes the stage.
Each panel has its own chain through draw setup. The figure runs image once, on panel 0.
`scene.applied_keys` records calls, including a call that finds nothing to change.

## Inputs known before execution

Before the first call, `_set_runs` creates a run for every enabled item on the panel. Its `settings`
and probability decision (`applied`) are available immediately. An absent run or a false decision
leaves the later step out. A true decision says the step is scheduled. Only `scene.applied_keys`
records which calls have started. Draws, writes and callbacks become available as they happen.
The reader can be an `apply` call, a later callback of that mutator, or the core recording planner.
The second column names the item whose `apply` has yet to run.

| Reader | Later item | Input available before its call |
|:---|:---|:---|
| panels | panel-letter | Reserve a distinct letter per panel if lettering is selected |
| event-number | event-gap | Minimum separation share for the count bound |
| event-number | event-shift | Whether to use zero margins |
| event-number | peak-width | Width endpoints for minimum span and possible recording intervals |
| event-number | step-width | Width endpoints for minimum span and possible recording intervals |
| event-number | peak-skew | Whether reshaping requires the conservative peak bound |
| event-number | peak-foot-left | Whether reshaping requires the conservative peak bound |
| event-number | step-overshoot | Check whether height, place and width are fixed and use their values if so |
| event-number | cooling | Allowed directions for the heating bell |
| event-number | return-loop | Whether to reserve the bare step on both sides |
| event-number | record-step | Step bounds for the span covered by whole recording intervals |
| step-width.event_drawn | record-step | Step bounds for feasible widths of one bare step |
| event-gap.place | record-step | Step bounds for the room available to separate events |
| recording.plan | record-step | Step bounds and a copy of the stream to preview the last sample |
| range-width | range-place | Warmest allowed centre in °C |
| range-width | x-margin | Minimum cold-side margin as a share of the window |
| range-place | x-margin | Minimum cold-side margin as a share of the window |
| range-width | record-step | A custom grid can stop short of the edge when autoscaled |
| range-place | record-step | A custom grid can stop short of the edge when autoscaled |
| curve-left-end | line-breaks | Reserve the minimum count times the minimum length share |

Each panel has a [Rules](RULES.md) object. A step may leave it alone or use `set` to install a
value or callback for later steps. To narrow a subsequent draw, intersect its requested bounds with
the limits implied by the current panel using `constrain`. Draw from that intersection, leaving the
configuration unchanged. For example, 025 reserves room for 022, then 022 uses the actual retained
grid to bound the count and lengths. Similarly 023 bounds the width before 024 draws the centre
and 052 draws the cold margin. An empty intersection raises `PlotFailed`. The panel record separates
rule writes, tightened bounds and actual calls. A single call can make zero or several writes.

## Reading the operation table

A bare key denotes `apply`. A suffix is a callback, except for the core call `recording.plan`.
Read multiple suffixes from left to right.
For example, 028 registers `layout_done` during `apply`, then registers `draw_labels` at layout completion
and `draw_final` during labelling. [Scene.fire](scene.py) calls a snapshot in registration order.
Thus the phase of registration precedes the owner's chain position when comparing callbacks at one firing.
A row applies only when both operations act on the same resource. It never requires another item to be on.

- [Event counts](width_budget.py) use the candidate event kinds and lower bounds on their spans in
  the 100 K frame. A narrower additional event can change the spacing, so feasible counts may have gaps.
  Item 001 samples from the allowed counts. Item 007 can restrict a single bare step to width bands
  compatible with whole recording intervals, using the direction already set by 027.
- [Events](stages.py) draw shapes, then place, then lift. Item 002 installs a rule. Its `place` operation
  uses the final margins, range and reaches, the width endpoints from 006 and 007, and whether the
  bell parameters in 010 are fixed. Each retry repeats `event_drawn` before using the replacement.
  If the widths do not fit, [placement](width_budget.py) reserves the other events' minimum widths
  and records accepted limits after ordering the events. Both the core and item 002 use this calculation.
  Item 028 reserves room after mirroring and creates the return events after scaling and placement.
- [Recording](recording.py) plans after placement and before `events_placed`. With 021 selected,
  it previews the last sample on a copy of 021's stream. It accounts for the direction, margins,
  reserved mirror reach and separation share. It can move centres and store a required span in K
  before 028 builds return events. Item 021 draws on its original stream during the curve stage
  and uses that span to select a feasible interval. This preview adds no mutator to the chain.
- Parent `curve_prepared` runs before curve-stage calls. After the parent is built, each branch inherits
  defaults and fires the same hook again (`branch_prepared` below). Item 010 drops inherited bells before
  028 computes the meeting points. Each branch then gets its own truth and build callbacks.
- [Layout](stages.py) executes placement and map wrappers after registration. Item 022 stores gaps in °C
  for parent and return events, then converts the cuts at layout completion. With strips, 035 leaves
  assignment to 062, which records the selected strip axes. Item 035 applies its limits to those axes.
- [Drawing](draw.py) fires axes, curves, labels, layout and final hooks. Each late axis has a local
  `axes_ready` firing. Items 079–082 select events during setup. Item 110 uses their anchors across
  panels to bound the shared text size at `draw_axes`. During `draw_curves`, the first of 079–082
  to place text registers a [final fit](event_layout.py) and 101 checks both sides of the fragment.
  Item 067 supplies a preview of names above curves before placing them at `draw_labels`.
  At `draw_final`, 083 sets exact arrow lengths and 087 keeps scan rates inside their strips.
  Items 098 and 099 check [inset positions](zooms.py) against those labels and the fragment before
  the final event fit. Items 027, 028 and 084 schedule [direction word fitting](direction_layout.py)
  during `draw_labels`, so all three use the final event boxes. Item 101 then checks the optional
  arrow and the ink of labels drawn before its opaque background at both resolutions.
- Image steps transform the figure and all panels' points. JPEG encoding follows the image calls.

## Event label placement

Items 079–082 preserve curve, branch, anchor, side and stack order. Stacks start 4 pt from the
anchor or the far end of a vertical peak arrow on that side. Margins can grow. Zooms trigger
refitting. At layout and export dpi, styled and rotated boxes include frames and need 2 pt
vertically where they overlap in x. Fixed text, legends with borders and insets with numbers
and titles reserve space.

Item 072 sets the final `inside` position at `draw_final` and `below` at `draw_layout`.
For `outside right`, `draw_axes` sets the anchor. With additional axes, a nested `draw_layout`
can shift it beyond the scales. Event labels and direction words use the visible legend's
resulting box at both resolutions.

Quick orders minimise the number of labels nearer another labelled event than their own, then
total movement. If none fits, [`_column_overflow`](event_layout.py) skips the longer search
when labels crossing a common x, including gaps, exceed the height available above or below
a required edge. This rejects only that combination of format, frame and obstacles.
Each frame allows 10,000 neighbouring orders for the drawn format and 10,000 across alternatives.
The fit tries the fewest permitted rotation (079–081) and spelling (081) changes per panel.
Runs record effective values and `layout_changes`.

If all formats fail with the legend fixed, a panel with only the main axes and no explicit location from 072
may retry quick orders with an automatic legend. Its centre stays in the original quadrant.
Item 067 suppresses duplicate letter samples at `layout_done`. Item 070 sets the heading at
`draw_axes`. The core then builds the legend. During `draw_curves`, 070 registers the heading
and 084 draws any direction arrows. Samples and heading move with the legend. Letters at curve
ends stay fixed during this retry. At both resolutions the legend border plus one pixel must stay inside the frame,
avoid paths from labels to anchors and clear fixed marks, labels and arrows from 083 and 084 by
4 pt. Direction words and [readability checks](readability.py) keep the moved legend fixed.
If the labels fit except for a results table alone in its corner, a panel with only the main axes
can slide the entire table within that corner. If fitting still fails, dataset generation records
an [`event-fit` warning](README.md#layout-warnings). In a single panel it tries permitted formats
and quick orders to reduce the total vertical overhang without increasing any label's overhang.
Text outside the canvas still raises `PlotFailed`.

After both readability checks, an unframed label still at a 4 pt vertical offset can move outward
if its glyph and a stroke or marker each cover at least half the same export pixel. It takes the
first whole-pixel step up to one font size that removes shared ink, preserves clearances and keeps
its anchor among the nearest to the label centre at both resolutions. Otherwise it stays put.
If either recheck fails, all these shifts are undone before image filtering.

The [final placement pass](placement.py) then checks [corner stacks and movable `auto` legends](placement_blocks.py),
[event labels](placement_events.py) and finally endpoint names, letters and per-curve rates together.
It can shift an obstructed event label and the labels farther out on that event by up to twice the
sum of its font size and the 2 pt gap. A borderless backing moves with the text. Outlined frames
and arrows stay fixed. Each trial is checked at both resolutions. A rejected trial restores the
previous layout. Panels with unresolved text collisions keep their positions while the other panels
continue through this pass. The [dataset checks](layout_quality.py) measure the result before PNG export.

## Checked operations

| Before | After | Resource |
|:---|:---|:---|
| curve-count | event-number | Curves to populate |
| curve-count | name-text | Number of distinct names required |
| panels | zoom-panel | Figure grid |
| panels | panel-letter | Grid size within the available alphabet |
| event-number | event-gap.place | Event count |
| event-number | step-width.event_drawn | Eligibility for a single bare step |
| event-shift | step-width.event_drawn | Recording margin |
| range-width | step-width.event_drawn | Margin relative to the chosen width |
| cooling | step-width.event_drawn | Scan direction for bare step eligibility |
| step-overshoot | step-width.event_drawn | Heating bell selection |
| event-shift | range-width | Margin to scale |
| range-width | range-place | Chosen width limits the coldest centre |
| range-width | x-margin | Window width for the cold margin |
| range-place | x-margin | Rounded window start for the cold margin |
| x-unit | x-margin | Axis units for absolute zero |
| event-shift | event-gap.place | Window margins |
| range-place | event-gap.place | Window centre |
| peak-width.event_drawn | event-gap.place | Peak width and both configured endpoints |
| step-width.event_drawn | event-gap.place | Step width and both configured endpoints |
| range-width.event_drawn | event-gap.place | Scaled event sizes |
| peak-skew.event_drawn | event-gap.place | Peak shape |
| peak-foot-left.event_drawn | event-gap.place | Peak reach |
| step-overshoot.event_drawn | event-gap.place | Bell reach and whether all bell parameters are fixed |
| cooling.event_drawn | event-gap.place | Mirrored peak |
| return-loop.event_drawn | event-gap.place | Reserved return reach |
| event-gap.place | return-loop.events_placed | Placed events before the return |
| event-gap.place | recording.plan | Separation share and placed centres |
| event-shift | recording.plan | Margin for the first recorded span |
| cooling | recording.plan | Scan direction and grid anchor |
| return-loop | recording.plan | Reserve mirrored reach when refining peaks |
| range-width.event_drawn | recording.plan | Actual widths in K |
| recording.plan | return-loop.events_placed | Adjusted parent centres before creating the return |
| recording.plan | record-step | Required span in K before drawing the grid |
| cooling | step-overshoot.event_drawn | Recording direction |
| step-overshoot.event_drawn | step-overshoot.curve_prepared | Bell parameters |
| scan-rate.events_placed | return-loop.events_placed | Event height |
| peak-width.event_drawn | range-width.event_drawn | Base peak width |
| step-width.event_drawn | range-width.event_drawn | Base step width |
| peak-skew.event_drawn | cooling.event_drawn | Heating profile |
| peak-foot-left.event_drawn | cooling.event_drawn | Heating profile |
| cooling.event_drawn | return-loop.event_drawn | Peak reach |
| peak-skew.event_drawn | return-loop.event_drawn | Peak reach |
| peak-foot-left.event_drawn | return-loop.event_drawn | Peak reach |
| noise-grain | noise-along | Noise model |
| cooling | record-step | Direction of the grid anchor |
| event-gap.place | record-step | Narrowest retained event |
| range-width.event_drawn | record-step | Scaled event width for sample spacing |
| return-loop.events_placed | curve-left-end | Return events on the shared recording grid |
| record-step | curve-left-end | Recording grid |
| record-step | line-breaks | Available recorded span |
| curve-left-end | line-breaks | Remaining room for gaps after both ends are cut |
| x-margin | curve-left-end.draw_curves | Explicit limits take precedence over restored limits |
| record-step | jump | Sample spacing |
| curve-left-end | jump | Final recording interval |
| jump | return-loop.branch_prepared | Baseline at the turn |
| step-overshoot.branch_prepared | return-loop.branch_prepared | Branch baseline without inherited bells |
| curve-spacing | strips | Vertical placement |
| curve-spacing | y-offset | Vertical placement |
| strips | y-offset | Vertical placement |
| curve-spacing | y-sign | Vertical placement |
| strips | y-sign | Vertical placement |
| signal-strength | y-offset | Scaled map |
| y-unit | y-offset | Plot units |
| y-offset | y-sign | Offset map |
| right-scale | line-breaks | Axis assignment before cuts |
| right-scale.layout_done | line-breaks.layout_done | Line ownership |
| right-scale.draw_axes | line-breaks.draw_axes | Uncut data limits |
| right-scale | strips | Selected curves |
| strips.draw_axes | right-scale.draw_curves | Right strip axes |
| right-scale.draw_curves | strips.draw_curves | Constrained strip limits |
| x-unit | line-breaks.layout_done | Final temperature unit |
| line-breaks.layout_done | markers.layout_done | Cut samples |
| name-text | name-place.layout_done | Curve names |
| name-results.draw_axes | legend-place.draw_axes | Legend entries |
| legend-frame.draw_curves | text-backing.draw_labels.draw_final | Legend edge before face opacity |
| peak-line.draw_final | area-hatch.draw_final | Shared chord on the same peak |
| range-width | second-quantity | Full window width for mass step spans |
| range-place | second-quantity | Window start for mass step positions |
| x-unit | second-quantity | Temperature coordinates of the mass curve |
| curve-colors | second-quantity | Remaining palette colours |
| curve-dash | second-quantity | Dash options and used line styles |
| curve-thickness | second-quantity | Stroke width from the first curve |
| second-quantity.draw_labels | right-scale.draw_curves.draw_labels | Mass axis extent before measuring the outer scale |
| direction-arrow.draw_curves | cooling.draw_labels | Explicit direction marks |
| direction-arrow.draw_curves | return-loop.layout_done.draw_labels | Explicit direction marks |
| return-loop.layout_done.draw_labels | return-loop.layout_done.draw_labels.draw_final | Fallback words |
| tick-step.draw_labels | tick-start.draw_labels | Major locator |
| tick-step.axes_ready | tick-start.axes_ready | Late major locator |
| tick-start.draw_labels | strips.draw_curves.draw_labels | Strip locator |
| y-title-turn.draw_labels | right-scale.draw_curves.draw_labels | Title rotation |
| title-distance.draw_layout | title-distance.draw_final | Check final tick clearance within the allowed distances on each axis |
| title-distance.draw_layout | right-scale.draw_curves.draw_labels.draw_layout | Right title offset |
| second-quantity.draw_labels | legend-place.draw_curves.draw_labels.draw_layout | Mass scale extent before placing the outside legend |
| strips.draw_curves.draw_labels | legend-place.draw_curves.draw_labels.draw_layout | Final strip tick labels before measuring scale widths |
| right-scale.draw_curves.draw_labels | legend-place.draw_curves.draw_labels.draw_layout | Right scale title and initial offset even without a later adjustment |
| title-distance.draw_layout | legend-place.draw_curves.draw_labels.draw_layout | Additional axis title distances before measuring the outside edge |
| right-scale.draw_curves.draw_labels.draw_layout | legend-place.draw_curves.draw_labels.draw_layout | Adjusted right spine position before placing the outside legend |
| grid-lines.draw_final | grid-style.draw_final | Visible grid |
| right-scale | font-size.draw_axes | Selected curves and right scale proportions for strip room |
| strips | font-size.draw_axes | Shared or separate strip scales |
| font-family | font-size.draw_axes | Glyph metrics at the selected events |
| event-temperature | font-size.draw_axes | Selected temperature anchors |
| event-heat | font-size.draw_axes | Selected heat anchors |
| event-word | font-size.draw_axes | Selected word anchors |
| event-letter | font-size.draw_axes | Selected letter anchors |
| font-size.draw_axes | event-temperature.draw_curves | Font size for temperature labels |
| font-size.draw_axes | event-heat.draw_curves | Font size for heat labels |
| font-size.draw_axes | event-word.draw_curves | Font size for event words |
| font-size.draw_axes | event-letter.draw_curves | Font size for event letters |
| event-temperature.draw_curves | event-arrow.draw_curves | Temperature labels |
| event-heat.draw_curves | event-arrow.draw_curves | Heat labels |
| event-word.draw_curves | event-arrow.draw_curves | Event words |
| event-letter.draw_curves | event-arrow.draw_curves | Event letters |
| right-scale.draw_curves | zoom-fragment.draw_curves | Fixed right scale before checking fragment height |
| strips.draw_curves | zoom-fragment.draw_curves | Actual strip limits before checking fragment height |
| event-arrow.draw_curves | zoom-fragment.draw_curves | Arrow offsets before checking both sides |
| name-place | zoom-fragment.draw_curves | Preview of names above curves at each candidate scale |
| name-place.draw_curves | zoom-fragment.draw_curves | End labels and callouts before checking both sides |
| legend-place.draw_curves | zoom-fragment.draw_curves | Inside legend before checking both sides |
| event-temperature.draw_curves | zoom-fragment.draw_curves | Temperature refit |
| event-heat.draw_curves | zoom-fragment.draw_curves | Heat refit |
| event-word.draw_curves | zoom-fragment.draw_curves | Word refit |
| event-letter.draw_curves | zoom-fragment.draw_curves | Letter refit |
| strips.draw_curves | rate-text.draw_final | Actual strip limits before placing each rate by the start |
| rate-text.draw_final | inset.draw_final | Keep the rate on its strip before placing an inset |
| rate-text.draw_final | inset-other.draw_final | Keep the rate on its strip before placing an inset |
| zoom-fragment.draw_labels | inset.draw_final | Fragment footprint |
| zoom-fragment.draw_labels | inset-other.draw_final | Fragment footprint |
| event-temperature.draw_curves | inset.draw_final | Temperature labels and allowed rotations |
| event-temperature.draw_curves | inset-other.draw_final | Temperature labels and allowed rotations |
| event-heat.draw_curves | inset.draw_final | Heat labels and allowed rotations |
| event-heat.draw_curves | inset-other.draw_final | Heat labels and allowed rotations |
| event-word.draw_curves | inset.draw_final | Event words and allowed spellings and rotations |
| event-word.draw_curves | inset-other.draw_final | Event words and allowed spellings and rotations |
| event-letter.draw_curves | inset.draw_final | Event letters |
| event-letter.draw_curves | inset-other.draw_final | Event letters |
| event-arrow.draw_final | inset.draw_final | Exact arrow offsets for the label fit |
| event-arrow.draw_final | inset-other.draw_final | Exact arrow offsets for the label fit |
| italic | inset.draw_final | Symbol style for alternate event spellings |
| italic | inset-other.draw_final | Symbol style for alternate event spellings |
| italic.draw_labels | event-word.draw_curves.draw_final | Initial style of event symbols |
| inset.draw_final | inset-other.draw_final | First inset and its labels |
| inset.draw_final | event-temperature.draw_curves.draw_final | Inset footprint |
| inset.draw_final | event-heat.draw_curves.draw_final | Inset footprint |
| inset.draw_final | event-word.draw_curves.draw_final | Inset footprint |
| inset.draw_final | event-letter.draw_curves.draw_final | Inset footprint |
| inset-other.draw_final | event-temperature.draw_curves.draw_final | Other inset footprint |
| inset-other.draw_final | event-heat.draw_curves.draw_final | Other inset footprint |
| inset-other.draw_final | event-word.draw_curves.draw_final | Other inset footprint |
| inset-other.draw_final | event-letter.draw_curves.draw_final | Other inset footprint |
| name-place.layout_done | event-temperature.draw_curves.draw_final | Letter samples that move with the automatic legend |
| name-place.layout_done | event-heat.draw_curves.draw_final | Letter samples that move with the automatic legend |
| name-place.layout_done | event-word.draw_curves.draw_final | Letter samples that move with the automatic legend |
| name-place.layout_done | event-letter.draw_curves.draw_final | Letter samples that move with the automatic legend |
| names-heading.draw_curves | event-temperature.draw_curves.draw_final | Registered heading that moves with the automatic legend |
| names-heading.draw_curves | event-heat.draw_curves.draw_final | Registered heading that moves with the automatic legend |
| names-heading.draw_curves | event-word.draw_curves.draw_final | Registered heading that moves with the automatic legend |
| names-heading.draw_curves | event-letter.draw_curves.draw_final | Registered heading that moves with the automatic legend |
| direction-arrow.draw_curves | event-temperature.draw_curves.draw_final | Fixed direction arrows to clear when moving the automatic legend |
| direction-arrow.draw_curves | event-heat.draw_curves.draw_final | Fixed direction arrows to clear when moving the automatic legend |
| direction-arrow.draw_curves | event-word.draw_curves.draw_final | Fixed direction arrows to clear when moving the automatic legend |
| direction-arrow.draw_curves | event-letter.draw_curves.draw_final | Fixed direction arrows to clear when moving the automatic legend |
| legend-place.draw_final | event-temperature.draw_curves.draw_final | Inside legend after fitting its columns |
| legend-place.draw_final | event-heat.draw_curves.draw_final | Inside legend after fitting its columns |
| legend-place.draw_final | event-word.draw_curves.draw_final | Inside legend after fitting its columns |
| legend-place.draw_final | event-letter.draw_curves.draw_final | Inside legend after fitting its columns |
| legend-place.draw_layout | event-temperature.draw_curves.draw_final | Legend below the panel after label spacing |
| legend-place.draw_layout | event-heat.draw_curves.draw_final | Legend below the panel after label spacing |
| legend-place.draw_layout | event-word.draw_curves.draw_final | Legend below the panel after label spacing |
| legend-place.draw_layout | event-letter.draw_curves.draw_final | Legend below the panel after label spacing |
| legend-place.draw_axes | event-temperature.draw_curves.draw_final | Outside right anchor when no scale adjustment follows |
| legend-place.draw_axes | event-heat.draw_curves.draw_final | Outside right anchor when no scale adjustment follows |
| legend-place.draw_axes | event-word.draw_curves.draw_final | Outside right anchor when no scale adjustment follows |
| legend-place.draw_axes | event-letter.draw_curves.draw_final | Outside right anchor when no scale adjustment follows |
| legend-place.draw_curves.draw_labels.draw_layout | event-temperature.draw_curves.draw_final | Outside right legend after the scale adjustment |
| legend-place.draw_curves.draw_labels.draw_layout | event-heat.draw_curves.draw_final | Outside right legend after the scale adjustment |
| legend-place.draw_curves.draw_labels.draw_layout | event-word.draw_curves.draw_final | Outside right legend after the scale adjustment |
| legend-place.draw_curves.draw_labels.draw_layout | event-letter.draw_curves.draw_final | Outside right legend after the scale adjustment |
| event-arrow.draw_final | event-temperature.draw_curves.draw_final | Exact arrow length before final fit |
| event-arrow.draw_final | event-heat.draw_curves.draw_final | Exact arrow length before final fit |
| event-arrow.draw_final | event-word.draw_curves.draw_final | Exact arrow length before final fit |
| event-arrow.draw_final | event-letter.draw_curves.draw_final | Exact arrow length before final fit |
| event-temperature.draw_curves.draw_final | zoom-fragment.draw_labels.draw_final | Final text boxes |
| event-heat.draw_curves.draw_final | zoom-fragment.draw_labels.draw_final | Final text boxes |
| event-word.draw_curves.draw_final | zoom-fragment.draw_labels.draw_final | Final text boxes |
| event-letter.draw_curves.draw_final | zoom-fragment.draw_labels.draw_final | Final text boxes |
| event-temperature.draw_curves.draw_final | cooling.draw_labels.draw_final | Final boxes before direction words |
| event-heat.draw_curves.draw_final | cooling.draw_labels.draw_final | Final boxes before direction words |
| event-word.draw_curves.draw_final | cooling.draw_labels.draw_final | Final boxes before direction words |
| event-letter.draw_curves.draw_final | cooling.draw_labels.draw_final | Final boxes before direction words |
| event-temperature.draw_curves.draw_final | return-loop.layout_done.draw_labels.draw_final | Final boxes before loop words |
| event-heat.draw_curves.draw_final | return-loop.layout_done.draw_labels.draw_final | Final boxes before loop words |
| event-word.draw_curves.draw_final | return-loop.layout_done.draw_labels.draw_final | Final boxes before loop words |
| event-letter.draw_curves.draw_final | return-loop.layout_done.draw_labels.draw_final | Final boxes before loop words |
| event-temperature.draw_curves.draw_final | direction-arrow.draw_labels.draw_final | Final boxes before direction words |
| event-heat.draw_curves.draw_final | direction-arrow.draw_labels.draw_final | Final boxes before direction words |
| event-word.draw_curves.draw_final | direction-arrow.draw_labels.draw_final | Final boxes before direction words |
| event-letter.draw_curves.draw_final | direction-arrow.draw_labels.draw_final | Final boxes before direction words |
| legend-place.draw_final | cooling.draw_labels.draw_final | Explicit inside legend position before direction words |
| legend-place.draw_layout | cooling.draw_labels.draw_final | Legend below the panel before direction words |
| legend-place.draw_axes | cooling.draw_labels.draw_final | Outside right anchor when no scale adjustment follows |
| legend-place.draw_curves.draw_labels.draw_layout | cooling.draw_labels.draw_final | Legend beyond the scales before direction words |
| inset.draw_final | cooling.draw_labels.draw_final | Inset, ticks and labels before direction words |
| inset-other.draw_final | cooling.draw_labels.draw_final | Other inset and labels before direction words |
| zoom-fragment.draw_labels | cooling.draw_labels.draw_final | Fragment footprint and arrow before direction words |
| event-arrow.draw_final | cooling.draw_labels.draw_final | Final arrow shafts before direction words |
| legend-place.draw_final | return-loop.layout_done.draw_labels.draw_final | Explicit inside legend position before direction words |
| legend-place.draw_layout | return-loop.layout_done.draw_labels.draw_final | Legend below the panel before direction words |
| legend-place.draw_axes | return-loop.layout_done.draw_labels.draw_final | Outside right anchor when no scale adjustment follows |
| legend-place.draw_curves.draw_labels.draw_layout | return-loop.layout_done.draw_labels.draw_final | Legend beyond the scales before direction words |
| inset.draw_final | return-loop.layout_done.draw_labels.draw_final | Inset, ticks and labels before direction words |
| inset-other.draw_final | return-loop.layout_done.draw_labels.draw_final | Other inset and labels before direction words |
| zoom-fragment.draw_labels | return-loop.layout_done.draw_labels.draw_final | Fragment footprint and arrow before direction words |
| event-arrow.draw_final | return-loop.layout_done.draw_labels.draw_final | Final arrow shafts before direction words |
| legend-place.draw_final | direction-arrow.draw_labels.draw_final | Explicit inside legend position before direction words |
| legend-place.draw_layout | direction-arrow.draw_labels.draw_final | Legend below the panel before direction words |
| legend-place.draw_axes | direction-arrow.draw_labels.draw_final | Outside right anchor when no scale adjustment follows |
| legend-place.draw_curves.draw_labels.draw_layout | direction-arrow.draw_labels.draw_final | Legend beyond the scales before direction words |
| inset.draw_final | direction-arrow.draw_labels.draw_final | Inset, ticks and labels before direction words |
| inset-other.draw_final | direction-arrow.draw_labels.draw_final | Other inset and labels before direction words |
| zoom-fragment.draw_labels | direction-arrow.draw_labels.draw_final | Fragment footprint and arrow before direction words |
| event-arrow.draw_final | direction-arrow.draw_labels.draw_final | Final arrow shafts before direction words |
| name-place.draw_final | zoom-fragment.draw_labels.draw_final | Final curve names before checking covered ink |
| legend-place.draw_final | zoom-fragment.draw_labels.draw_final | Inside legend before checking covered ink |
| rate-text.draw_final | zoom-fragment.draw_labels.draw_final | Final strip rates before checking covered ink |
| cooling.draw_labels.draw_final | zoom-fragment.draw_labels.draw_final | Final direction words before checking covered ink |
| return-loop.layout_done.draw_labels.draw_final | zoom-fragment.draw_labels.draw_final | Final loop words before checking covered ink |
| direction-arrow.draw_labels.draw_final | zoom-fragment.draw_labels.draw_final | Explicit direction words before checking covered ink |
| caption | page-text | Page dimensions including the caption |
| caption | neighbour | Available pixels after the caption |
| page-text | neighbour | Available pixels after page text |
| neighbour | page-margins | Combined page dimensions before cropping |
| footer | outer-border | Page content |
| outer-border | page-margins | Framed page |
| rotation | stretch | Transformed pixels |
| dpi | two-color | Resampled pixels |
| two-color | specks | Binary image |

[Validation](transitions.py) checks these rows against literal registrations, including the shared
`fit_labels` helper and the nested registration for fragment clearance. New indirect registrations
need corresponding source inspection and a test. The phase model compares one firing, one placement
attempt and one parent with a branch. It cannot determine which conditional operations run or prove
that parameters fit. [Runtime tests](tests/test_mutator_graph.py) check representative calls.
