# 118 `page-margins`: edge of the picture

Each side of the picture (left, right, top, bottom) gets its own number a drawn from `margin` = [A, B], with −1/2 < A ≤ B, in shares of the picture's width (left, right) or height (top, bottom). A positive a adds a white margin of that width on that side; a negative one cuts a strip |a| wide off it, with whatever lay in it, a part of a label included. For each dimension the first margin leaves room for the largest allowed opposite margin. The second uses the first margin's actual rounded pixels. Both together must leave at least one pixel after rounding. If no pair is feasible the plot fails. The image size follows, and the recorded points move with the picture.

Rows stay when a point is cut away, with the flags `inside_box` and `inside_image` telling where the point lies.
