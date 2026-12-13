# 72 `legend-place`: place of the legend

The legend position is drawn from `place`. With `inside`, its lower left corner is uniform over the room available inside the frame. With `outside right`, it stands beyond the right scales, centred on the frame's height, and the plot title wraps to fit beside it. With `below`, the legend sits under the final X label and any panel letter, centred on the frame. The names use as many columns as fit within 90% of the panel width at their font size, up to six, allowing for the heading.

A lone curve receives a name as in `name-place`. Plots without legends are unchanged. The axes make room for an external legend on the original canvas. If an inside legend is too tall, its rows flow into additional columns in their original order. If the legend or title still does not fit, the plot is skipped and listed in `failed.csv`.
