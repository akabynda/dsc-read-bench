# 86 `mass-text`: mass inside the axes

The sample mass is written inside the axes, in a corner not taken by another text block (the legend, other corner texts), else in any corner, chosen at random, in the form `form`: `{m} mg`, `m = {m} mg` or `Sample mass: {m} mg`. With several curves their masses stand in curve order in the one text, as the title lists them ("5.2, 7.1 mg"; "5,2; 7,1 mg" with a decimal comma).

Long lists wrap between masses at the output resolution. The last mass keeps its unit. The record holds the full text on one line. For curves on the main axes, a wrapped list reserves room in the vertical margin on its side, up to one data range, unless the limit is explicit. A list that leaves the axes after layout raises `PlotFailed`.
