# 20 `start-hook`: curve leaving at the edge of the record

An exponential is added at the start of the record, at its end, or at both, as drawn from the list `ends` (start, end, both) for the plot. At its edge it equals `size` = [A, B] times the height of the curve's highest event, with 0 < A, up or down at random, and it falls off inward over `length` = [A, B] times the window's width, with 0 < A ≤ B < 1. Size, length and direction are drawn for each curve and each edge. The start is the cold edge on heating and the hot edge on cooling.
