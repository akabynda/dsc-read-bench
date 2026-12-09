# 133 `inset-other`: inset of other data

Inside the axes, in the corner where least is drawn, stands a small plot of something else, with its own axes, numbers and labels (such as Time (h) and ΔH (J/g)), as drawn from `data` (points, line): four to eight points along a random straight line with a little scatter, or a smooth random line, the sum of three random bumps on a level. Its width and height are a share of the plot's axes drawn from `size` = [A, B], with 0 < A ≤ B < 1/2. The corner is chosen once the axes' limits are final: what is drawn so far (lines, texts, legends, other insets) is marked on a grid over the axes, and the corner whose place, the inset with its numbers and labels, holds the least of it wins.

The inset gets no label rows; points of the curves under it are flagged as covered.
