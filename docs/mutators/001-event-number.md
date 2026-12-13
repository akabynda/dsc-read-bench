# 1 `event-number`: number of events

Each curve draws an integer from `count` = [A, B], with 0 ≤ A ≤ B ≤ 8 and B ≥ 1. Before the draw, the generator excludes counts that cannot fit even at the minimum widths and separation. At zero, a hidden event sets the baseline and noise without producing an event row.

By default events stand side by side between the recorded margins. The [width selection rule](../../dscgen/RULES.md#event-count-separation-and-widths) reserves space for the other events before choosing widths and centers. On plots with several events, events lower than one fifth of the highest drawn event are lifted to that threshold.
