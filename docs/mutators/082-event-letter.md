# 82 `event-letter`: letter or number beside an event

Beside every drawn event, on the side it faces (above or below a peak's top, after a step's Tg point, as seen on the screen), stands a sign of the kind `kind` drawn for the plot: `capital letters` A–Z, `small letters` a–z, `numbers` 1–20, `roman numbers` I–XX or `greek letters` α–ω (the 24 small letters). The events of one curve take different signs of that kind, drawn at random. Events on return branches are included, with distinct signs across all branches of each curve; too few signs for them skips the plot (`PlotFailed`).

The [event label placement rules](079-event-temperature.md) apply to the measured texts at layout and output dpi, including refitting after a zoom and skipping the plot (`PlotFailed`) if no placement fits.
