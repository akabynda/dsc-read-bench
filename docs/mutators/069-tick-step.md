# 69 `tick-step`: number of ticks

On each axis, separately, the tick step is drawn equally from the round steps (1, 2, 2.5 or 5 times a power of ten) that keep the number of ticks inside the axis limits between A and B, however the ticks are shifted (`tick-start`); `ticks` is [A, B], 2 ≤ A, 2A ≤ B. The ticks are placed with matplotlib's `MultipleLocator`, on every axes of the figure. A plot for which no round step does so is skipped. `x_step` and `y_step` are the drawn steps.
