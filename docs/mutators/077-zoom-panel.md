# 77 `zoom-panel`: zoomed plot beside

Beside the plot, on the side drawn from `side` (right, bottom), stands a second plot with its own axes, numbers, labels, title and look: the same lines, shown only on a stretch around one event chosen at random among all drawn events, r of the event's widths long, r drawn from `length` = [A, B] with 1 < A ≤ B, and not past the ends of the recording of the event's curve. Its vertical limits are those of the lines on the stretch with 5 % margins. The figure grows by the second plot's size, so the plot keeps its own. A plot without drawn events gets no second plot; nor does a panel of a figure, or a plot whose figure another item makes, on which the per-plot record says why.

The physical CSV retains the original axes. The [visual records](../../dscgen/README.md#event-appearances) include each repeated event on the second plot with its own coordinates and point visibility.
