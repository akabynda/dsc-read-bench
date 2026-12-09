# 29 `line-breaks`: breaks in the line

On each curve a random number of short pieces of the drawn line are not drawn: the number of breaks is drawn from the integer interval `number` = [A, B], with 1 ≤ A ≤ B, and each break's length from `length` = [A, B], with 0 < A ≤ B < 1/2, in shares of the window width; B of `number` times B of `length` must be below 1. The breaks lie at random places on the curve and do not overlap; if together they are as long as the curve's recorded temperatures (a coarse grid of item 27 can make it shorter than the window), the plot is skipped and listed in `failed.csv`. Only the line is cut: the axes keep the limits the whole curve gives, and a labelled point that falls into a break is still recorded.

The label columns `onset_in_break`, `peak_in_break` and `tg_in_break` are 1 if that point of the event lies in a break, 0 if not, and empty if the event has no such point.
