# 103 `legend-place`: place of the legend

With a legend, a lone curve's too (a curve without a name is named as `name-place` names it), where the legend stands is drawn from `place`: `inside` (inside the frame at a random place, whole inside it: its lower left corner at shares, drawn uniformly from 0 to 1, of the room the frame leaves around it), `outside right` (right of the frame, centred on its height, the plot's title wrapped again to fit beside it) or `below` (under the x axis and its label, centred, the names in as many columns as fit the figure's width at their font size, the heading no wider, at most six). The axes shrink to make room for a legend outside the frame. A plot without a legend is not changed; one whose legend or title right of the frame would still leave the figure is skipped and listed in `failed.csv`.

A legend below the plot follows the final axis label position, including its configured distance.
