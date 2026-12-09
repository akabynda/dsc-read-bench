# 1 `event-number`: number of events

Each curve gets a random number of events (peaks and steps), drawn for each curve from the integer interval `count` = [A, B], with 0 ≤ A ≤ B ≤ 8 and B ≥ 1. Several events on a plot are placed as the core places them: side by side, at least 5 K from the window edges, those lower than a fifth of the highest lifted to it. With 0 one event is still drawn and sets the size of the baseline and noise, but it is not put on the curve. If a curve's events do not fit the window in 10000 draws, the plot is skipped and listed in `failed.csv`.

Each drawn event gets its own label row with its own right answers; a curve with 0 events gets none.
