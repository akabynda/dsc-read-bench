# 27 `record-step`: recording step

The recorded points are spaced Δ_T·w apart in temperature, where w is the `width_K` of the narrowest event of the curve (for a curve with no drawn event, the one drawn for the sizes) and Δ_T is drawn for each curve from the interval `step` = [A, B], with 0 < A ≤ B ≤ 1/2 (the base records every 0.1 K). The points run in equal steps from where the recording starts, the window's left edge on heating and its right edge on cooling, and do not pass the other edge. Neighbouring points are joined by straight lines, so a large share makes a broken line. A plot whose grid would hold more than 100000 points is skipped and listed in `failed.csv`.

The right answers are those of the continuous curve; each labelled point lies on the noise-free polyline at its true temperature.
