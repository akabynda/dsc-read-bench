# 132 `inset`: inset

Inside the axes, in the corner where least is drawn, stands a small plot with its own axes and numbers: the same lines, shown only on a stretch around one event chosen at random among all drawn events, r of the event's widths long, r drawn from `length` = [A, B] with 1 < A ≤ B, and not past the ends of the recording of the event's curve. Its width and height are a share of the plot's axes drawn from `size` = [A, B], with 0 < A ≤ B < 1/2. The corner is chosen once the axes' limits are final: what is drawn so far (lines, texts, legends, other insets) is marked on a grid over the axes, and the corner whose place, the inset with its numbers, holds the least of it wins. An arrow from the inset to the event's top or Tg point is drawn or not, as drawn from `arrow` (yes, no); none when the event is under the inset. A plot without drawn events gets no inset.

The inset gets no label rows; points of the curves under it are flagged as covered.
