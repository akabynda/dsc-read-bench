# 81 `event-word`: word beside an event

Beside the drawn events, on the side each faces (above or below a peak's top, after a step's Tg point, as seen on the screen), stands the word for its type: at a melting peak the one of `melting` (`melting`, `Tm`), at a crystallization peak the one of `crystallization` (`crystallization`, `Tc`), at a step the one of `step` (`glass transition`, `Tg`). A peak on a curve recorded on cooling takes the crystallization word. `events` marks every event or one at random on each curve (`all`, `one per curve`) and `rotation` writes the word `horizontal` or `vertical`; each is drawn once for the plot. Events on return branches are included; one per curve is sampled across all its branches.

The [event label placement rules](079-event-temperature.md) apply to the measured texts at layout and output dpi, including refitting after a zoom and skipping the plot (`PlotFailed`) if no placement fits.
