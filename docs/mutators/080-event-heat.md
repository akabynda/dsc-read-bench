# 80 `event-heat`: heat beside a peak

Beside the drawn peaks, on the side each faces (above or below its top, as seen on the screen), its heat is printed, the right answer dH in J/g, for example "35.1 J/g", with `decimals` digits after the point, from [A, B] with A ≥ 0. `events` marks every peak or one at random on each curve (`all`, `one per curve`) and `rotation` writes the text `horizontal` or `vertical`; each is drawn once for the plot. Peaks on return branches are included; one per curve is sampled across all its branches.

The [event label placement rules](079-event-temperature.md) apply to the measured texts at layout and output dpi, including refitting after a zoom and skipping the plot (`PlotFailed`) if no placement fits.
