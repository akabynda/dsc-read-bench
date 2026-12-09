# 126 `peak-line`: line under a peak

Under a peak a straight segment joins two points of the drawn curve, at T1 = c − t1·w and T2 = c + t2·w, where c is the peak's top and w its full width at half height; t1 and t2 are drawn once per plot from `offset` = [A, B], 1 ≤ A ≤ B, and a point never goes past the end of the curve or half the way to a neighbouring event of the curve. `events` chooses the peaks, `all` or `one per curve` (a random peak of each curve); `line` is `solid` or `dashed`. The segment is thin and black, under the curves, and leaves the axis limits as they are.
