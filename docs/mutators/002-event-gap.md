# 2 `event-gap`: places of events

Each curve draws δ from `share` = [A, B], with 0 < A ≤ B ≤ 1. The centers of adjacent events must be at least δ times the sum of their facing reaches apart. At δ = 1 they cannot overlap. The [allowable interval](../../dscgen/RULES.md#event-count-separation-and-widths) accounts for the chosen shapes at their minimum widths, both margins and possible orders.

Placement tries a random order and either starting edge. If necessary it searches for an order that fits. Each center is uniform in the interval left by the preceding centers and the space reserved for the remaining events. The joint distribution depends on order and direction.
