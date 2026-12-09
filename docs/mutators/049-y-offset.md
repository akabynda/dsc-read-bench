# 49 `y-offset`: offset of the vertical numbers

One number is added to every number of the vertical axis: `offset` times R, up or down at random, where `offset` is drawn from [A, B], with 0 ≤ A ≤ B, for the plot and R is the height range of everything drawn of the curves once they have their vertical places (the highest plotted value of all their lines minus the lowest). The curves' values in plot units move by the same number and the axis with them, so the drawing does not change, only the printed numbers.

The limit columns `ylim0`, `ylim1` and `event_y` are in the printed numbers; the column `y_offset` holds the number added.
