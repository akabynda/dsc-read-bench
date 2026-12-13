# 43 `title-distance`: distance from the numbers to the label

Each axis draws its own `distance` from [A, B] points, with A ≤ B. The base distance is 4 pt. A negative value allows the label to overlap the tick numbers. The first two draws belong to the main X and Y. Further visible labels, including heat flow and mass on the right, follow axes registration order in `additional_axes`.

All panels receive their distances after the initial layout. If labels, panel letters or external legends need more room, the frames shrink along the affected dimensions. Canvas size, font sizes, distances, limits and tick steps stay fixed. The renderer tries narrower margins before reporting `PlotFailed` in `failed.csv`. Pixel coordinates refer to the final frames.
