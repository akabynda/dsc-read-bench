# 34 `scan-rate`: scan rate

The scan rate, 10 K/min in the base, is drawn from the list `rate` (K/min, each above 0), one for all curves or one for each curve as `scope` says (`one for all`, `per curve`). The events of a curve are multiplied by its rate / 10 after the core has placed and lifted them; the baseline and the noise stay. The title lists the rates of the curves in order, one number if they are all equal.

ΔH divides each event's area by its curve's rate, so it is the same as at 10 K/min.
