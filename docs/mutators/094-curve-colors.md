# 94 `curve-colors`: colors of curves

The curves, a lone one too, take their colors from a set drawn from `palette`: `bright` (the nine strong colors of matplotlib's tab10, its gray left out), `pale` (their nine light partners from tab20), `shades of gray` (from black to a light gray, 70 % white, evenly in the order of the curves), `one black` (every curve black) or `shades of one color` (one of the bright colors, picked at random, from dark to light, evenly in the order of the curves). In the bright and pale sets the curves get different colors in a random order; with more curves than colors, each curve beyond them takes a random one from the set. A lone curve takes a random color of the bright or pale set, black of the grays, or the darkest shade.

The `colors` column is the name of the set, and `color` each curve's color.
