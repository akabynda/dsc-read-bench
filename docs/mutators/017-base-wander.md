# 17 `base-wander`: wandering baseline

A smooth random line is added to each curve: independent random numbers smoothed by a Gaussian whose standard deviation is `length` = [A, B] times the window's width, with 0 < A ≤ B ≤ 1, then stretched to a range from lowest to highest point of `span` = [A, B] times the height of the curve's highest event, with 0 < A ≤ B < 1, and centered on zero over the window. Both numbers are drawn for each curve.
