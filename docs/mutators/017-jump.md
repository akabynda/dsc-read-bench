# 17 `jump`: jumps of the curve

Each curve gets an integer `count` of vertical jumps from [A, B], 1 ≤ A ≤ B. For each jump the generator draws its position, size, direction and behavior. It goes up or down with equal probability. Its `size` is a positive multiple of the curve's highest event height. With `after` set to `stays`, the offset persists. With `returns`, it decays exponentially with an e-folding temperature interval of `length` times the window width, with `length` in [A, B], 0 < A ≤ B < 1.

After items 21 and 25 set the recording grid, each jump position is uniform between the curve's first and last recorded temperatures. A draw at either endpoint moves one floating-point value inward to keep a sample on each side. Several jumps may fall between the same two samples. Each offset applies from the jump onward in recording order, toward lower temperatures on cooling.
