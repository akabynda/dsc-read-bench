# 76 `neighbour`: a picture of another kind beside the plot

Beside the plot the program draws another picture, chosen by `picture` (a spectrum with narrow peaks on its own axes, a grainy grey field, or a scheme of boxes and arrows), on the side `side` (left, right, top or bottom). Its size is a share drawn from `size` = [A, B], with 0 < A ≤ B ≤ 1, of the plot's width (left, right; the picture is as high as the plot) or of its height (top, bottom; as wide as the plot). The image grows by that picture, and all recorded points move with the plot. The requested extent is rounded to the nearest pixel. The available sides are those where the largest size gives at least one pixel. On the chosen side the size interval excludes values rounding to zero. The spectrum's numbers and labels stay inside the added picture. If no configured extent reaches a pixel or the labels cannot fit, the plot is skipped with `PlotFailed`.

The picture has no label rows: the plot's rows stay as they are.
