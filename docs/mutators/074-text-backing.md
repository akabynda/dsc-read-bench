# 74 `text-backing`: box under texts

A white box backs the legend and each registered text whose center after layout lies inside any axes, including insets and right axes. All panels share one opacity `density` drawn from [A, B], 0 ≤ A ≤ B ≤ 1. Zero is transparent and one is opaque. Each text box matches the extent used to flag covered points and retains any existing edge. Texts outside the axes, including exterior titles and tick labels, get no box.

With [legend-frame](073-legend-frame.md), only the legend's white face takes this opacity. Its edge stays opaque or absent, even at 0 or 1. Otherwise Matplotlib's `framealpha` applies the opacity to both the white face and the default edge. In the [final pass](../../dscgen/README.md#final-label-placement), a stroke touching only the backing leaves an event label in place. When the lettering moves, a borderless box travels with it. Both must clear the stroke at both resolutions.
