# 79 `cut-tip`: curve cut by the frame

The top or the bottom edge of the frame, as drawn from `side` (top, bottom), is not beyond the farthest point of the curves on that side but nearer: at the share `share` = [A, B], with 1/2 < A ≤ B < 1, of the way from the median of the curve that holds this point to the point. That side gets no margin, and everything beyond the edge is cut off.

Events whose points lie beyond the edge keep their label rows; those points have `inside_box` False.
