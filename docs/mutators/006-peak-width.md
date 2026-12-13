# 6 `peak-width`: peak width

The width at half height of each peak is a random share of the window's width, drawn for every peak from `width` = [A, B], with 0 < A ≤ B < 1; steps keep their width. The bend of the baseline drawn with a peak follows its new width by the generator's rule: a peak wider than 10 K gets its bend times (10 K / width)². The [width selection rule](001-event-number.md) reserves the space for each final shape, even for a lone event.
