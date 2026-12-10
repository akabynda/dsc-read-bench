# 162 `two-color`: black-and-white scan

Only black and white are left. The threshold is I₁ + I₀ (I₂ − I₁), where I₁ is the brightness of the lightest rendered curve or branch across all panels, including its transparency, and I₂ that of its axes' drawn background (both Pillow's grey value of the color, 0.299 R + 0.587 G + 0.114 B) and I₀ is drawn from `share` = [A, B], with 0 < A ≤ B < 1. Pixels brighter than the threshold become white, the others black, so thin lines get jagged. No pixel moves.
