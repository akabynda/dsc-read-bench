# 10 `step-width`: step width

The width of the sloped part of each step, the span of the tangent at its midpoint between the levels before and after, is a random share of the window's width, drawn for every step from `width` = [A, B], with 0 < A ≤ B < 1; peaks keep their width. A curve's events that do not fit the window side by side are drawn again, and a step alone on the plot is placed the same way, whole inside the window at least 5 K from its edges; if they do not fit in 10000 draws, the plot is skipped and listed in `failed.csv`.
