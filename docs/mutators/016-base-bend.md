# 16 `base-bend`: bow of the baseline

A curved baseline, whose bow in the base is 0.05 to 0.15 of the highest event's height, gets a bow of `bend` = [A, B] times that height, with 0 ≤ A ≤ B, drawn for each curve, up or down, the direction random. When the highest event is a peak wider than 10 K (scaled with the window's width) the bow is multiplied by (10 K / width)², as in the base. A straight baseline stays straight.
