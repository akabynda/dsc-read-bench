# 29 `calculated-curve`: calculated curve

Over one measured curve, chosen at random, a calculated curve is drawn at the same height: the curve's background and events without noise, ŷ(T) = b(T) + Σ ζ·e(T − υ·w), where each event's height is multiplied by ζ, drawn for each event from `height` = [A, B] with 0 < A ≤ B, and its place moved by υ times its width w, υ drawn for each event from `shift` = [A, B] with −1 < A ≤ B < 1. It has a color of its own, one of the palette's not used by the curves, and the name Calculated, shown in the legend; when the plot has no legend and the curve names go in a legend, one is put in a free corner.

The physical CSV contains the measured curves. The [visual records](../../dscgen/README.md#event-appearances) include the calculated curve's own event coordinates, boundaries and areas, with links to the measured events.
