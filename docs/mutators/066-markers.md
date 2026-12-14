# 66 `markers`: markers on the curves

Markers stand on every curve, a lone one too: their number on a curve is drawn from `count` = [A, B], 1 ≤ A ≤ B, and their size in points from `size` = [A, B], 0 < A ≤ B, both once for the plot, while each curve draws its own `shape` (`square`, `circle`, `triangle`, `star`) and `fill` (`filled`, or `hollow` with the inside empty). They sit on recorded points of the curve with equally many points between neighbours, the first and the last near the ends of the curve (a single one at its middle), in the curve's color; a return branch gets its own, and the legend shows them. A marker whose point falls in a break of the drawn line (`line-breaks`) is left out.

The legend caps each sample marker at the font size used to lay out the legend (8 pt). `font-size` can change the lettering later without resizing the samples. Markers on the curves keep their drawn size.
