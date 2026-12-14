# 86 `mass-text`: mass inside the axes

`form` selects `{m} mg`, `m = {m} mg` or `Sample mass: {m} mg`. Masses appear in curve order in a random free corner, or any corner if all are taken. Long lists wrap between masses at export resolution, keeping the unit with the last mass. The record keeps one line.

On the main axes, a wrapped list can reserve up to one data range in the adjacent vertical margin unless its limit is explicit. A list outside the axes raises `PlotFailed`. To clear strokes, the [final pass](../../dscgen/README.md#final-label-placement) can move the entire stack within its corner. It tries gaps below 5% of the frame width from the chosen side and below 20% of its height from the top or bottom.
