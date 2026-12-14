# 87 `rate-text`: rate inside the axes

The scan rate is written inside the axes as `place` says: `once in a corner`, a corner not taken by another text block (the legend, other corner texts), else any, chosen at random, with every curve's rate in curve order when they differ and one number when they are all equal; or `at each curve`, its own rate at its start of recording (the left end on heating, the right end on cooling). The unit after the number is `form`: `K/min`, `°C/min` or `°C min⁻¹`.

When a rate touches a curve name or letter in [start or letters mode](067-name-place.md) at layout or PNG resolution, it can move vertically within two label heights of the start. Placement tries the original side first, then the opposite side, keeping the rate inside its own frame. It prefers a nearby position clear of strokes at both resolutions and keeps the first fit if none is clear.

In strips each rate must fit within its own strip at layout and PNG resolution. Placement tries a 4 pt gap above or below the start. In a thin strip the gap can narrow. If the label spans the height of the start point, it moves 4 pt inward along the recording. The data anchor, unit and curve stay the same. A conflicting corner block can slide within its corner with all its rows. If no placement fits, the plot fails with `PlotFailed`.
