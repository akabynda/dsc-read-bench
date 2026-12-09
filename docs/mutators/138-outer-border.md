# 138 `outer-border`: a frame round the whole picture

A frame is drawn round the whole picture, labels included. Its line width is drawn from `width` = [A, B] in points, with 0 < A ≤ B (at the figure's dpi, at least one pixel), its color from `color` (black, gray, blue, red), unrelated to the width, and the gap between the picture and the frame from `margin` = [A, B], with 0 ≤ A ≤ B < 1, in shares of the picture's width (left, right) or height (top, bottom). The image grows by the gap and the line's width on each side, so the frame covers nothing, and the recorded points move with the plot.
