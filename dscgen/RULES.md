# Rules on one panel

Each panel has its own [Rules](rules.py) object. A stage installs defaults before its
[mutators run](DEPENDENCIES.md). A mutator can read a rule, replace it, add a new
one, or leave every rule unchanged. Reading and recording rules consume no random draws.

## Named values and callbacks

```python
scene.rules.set("events", "margin_K", 5)
scene.rules.set("event-shift", "margin_K", 0.0)
scene.rules.set("range-width", "margin_K", scene.rules.margin_K * 0.7)
assert scene.rules.owner("margin_K") == "event-shift"
```

`set(owner, name, value)` stores a scalar or callback. An unchanged value keeps its
owner. Use a stage name for a default and a mutator key for a change. Reading
`owner(name)` before the first write returns `None`. Direct assignments by extensions
are recorded under `custom`.

[Strips](mutators/strips.py) checks who set `place_vertically`. If it was
`curve-spacing`, strips runs that placement before applying its own layout.
`y-offset` and `y-sign` can then wrap the placement in order.

## Limits for one draw

`constrain(owner, parameter, requested, allowed, reason, **scope)` returns the closed
intersection `(max(a, c), min(b, d))` of the requested pair `(a, b)` and the allowed
pair `(c, d)`. A single common endpoint is valid. An empty intersection raises
`PlotFailed` with both ranges and the context. Pass the result to the draw or to the
next restriction on that draw. Other draws keep their own bounds.

```python
from dscgen import load, make_plot

cfg = (load().only(["event-number", "event-gap", "peak-width", "range-width"])
       .set("base", event="melting").set("event-number", count=5)
       .set("event-gap", share=0.9).set("peak-width", width=[0.009, 0.28])
       .set("range-width", width=70))
scene = make_plot(cfg, 7)
for entry in scene.rules.record()["constraints"]:
    print(entry["scope"], entry["parameter"], entry["requested"], entry["effective"])
```

[Width limits](width_budget.py) use kelvins and the final event indices.
[Zoom](mutators/zoom_fragment.py) restricts the selected fragment's length in event
widths, then its magnification at the drawn length.

## Reading plots.jsonl

Panel 0 is the top-level record. Every additional panel has a record in `panels`.

- `applied_keys` lists actual calls in order, even if a call changed nothing.
  The figure's image calls appear on panel 0 only.
- `rules.history` lists writes in order. Each has `name`, `owner`, `replaces`
  (the previous owner or null) and a `value` or `callback` name.
- `rules.constraints` lists only narrower ranges. Each has `owner`, `parameter`,
  `requested`, `allowed`, `effective`, `reason` and `scope`. Unbounded endpoints
  are the strings `"-inf"` and `"inf"`. Use the scope to match a restriction to
  the corresponding curve, branch, event or axis.

## Event count, separation and widths

[Item 1](../docs/mutators/001-event-number.md) examines each possible prefix of event
types. The first type on curve 0 comes from the plot knobs. The others come from fresh
copies of the streams keyed by curve and event, leaving parameter draws untouched.
The count is uniform over the requested integers that pass the lower bounds below.
Only selected runs contribute settings, after their probability decisions.

In the 100 K frame the available length D is 90 K, or 100 K with item 3.
Item 23 scales widths and margins together. The minimum widths are 2 K for a peak
and 3 K for a step unless items 6 and 7 supply new limits. Let δ be item 2's minimum
share, or 1 without item 2. At 2% the span L of a bare step of width w is
`w · atanh(0.96)`. For n equal steps the required length is `L · (1 + (n−1)δ)`.
Fixed heating bells use their measured span, allowing for bare steps when cooling
is possible. A variable bell always reserves the left half, and a return line
also reserves the bare right half. For peaks the lower bound is the Gaussian
span `w · √(ln 50 / ln 2)` or w when items 8 or 9 reshape the slopes.
Every event must fit individually and δ times the sum of the lower bounds must fit.

With [item 21](recording.py) the last sample may fall short of the far margin.
For window W, margin m and fixed spacing h, items 1 and 2 use the smaller of
`W − 2m` and `floor(W/h) · h − m`. For possible spacings [a, b], the maximum
recorded span is bounded by `min(W, floor(W/a) · b)` and the recording point limit.
Adding a narrower event can extend the recorded span, so every count is checked.
The scope records the available counts. A non-contiguous set is also stored in
curve `info.event-number` with the reasons for exclusions.

For a lone bare step, item 7 intersects the width range with the union of the
bands admitting k whole intervals. In window fractions, a step width x, margin
f and spacing share s must satisfy `f + x · atanh(0.96) ≤ k · s · x ≤ 1` and
`x · atanh(0.96) ≤ 1 − 2f`. Fitting draws keep their values. Within each rejected
gap the uniform quantile maps onto the union in proportion to band lengths.

[Item 2](../docs/mutators/002-event-gap.md) uses the final shapes, including bells
and the larger of the two slopes on both sides of mirrored peaks. For n > 1 equal
spans the upper share is `(D/L − 1)/(n−1)`. Otherwise it checks the requested
maximum and, if necessary, bisects the interval using [order feasibility](mutators/event_gap.py).
The search packs centers from the far margin. If the proposed permutation fails,
it keeps the earliest possible outgoing boundary for each subset of events.
This tests existence of an order without requiring equally probable orders.
If even the minimum share fails for these shapes, a new parameter draw keeps
the types. The mutator stream draws one uniform share per placed curve.

If the initial widths do not fit, [width selection](width_budget.py) reserves all
pending widths at their minima and uses a random priority. For event width w,
let l and r be left and right reaches per K of width. Pack the other events from
the two margins. B and A are the distances from the respective margins to the
nearest packed neighbours' centers plus δ times their facing reaches, or zero
on an empty side. Each of the four possible sums imposes an upper limit on w.

`max(lw, B + δlw) + max(rw, A + δrw) ≤ D`

The curve stream `[seed, 12, curve index]` supplies one uniform quantile per
original event index and the priority permutation. Later choices can have
narrower intervals. Event `info.width-budget` records the source, requested
and effective limits in K, selected width and zero-based draw rank.

Without item 2, the remaining space is split by uniform Dirichlet fractions.
With item 2, the placement stream chooses direction, order and uniform center
quantiles. A guard of eight units in the last place protects separations in
absolute temperatures. Exact fits may use closed intervals without the guard.
Curve `info.event-gap` records `method`, `draw` (shape draw starting at 1) and
`from_edge`. The curve has a total budget of 10000 shape draws. A proven
incompatibility fails immediately. Generation reports failures in `failed.csv`.
