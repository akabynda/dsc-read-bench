# 99 `name-text`: text of curve names

The kind of the curve names, a lone curve's too, is drawn from `kind`, one for the plot: `letter` (a, b, c, …), `number` (1, 2, 3, …), `substance` (different words drawn from the shared list `words.substances`), `composition` (one word of that list for the plot and a share in percent, "PET 35 wt%") or `time` ("40 min"). The numbers of compositions and times are different integers drawn from `numbers` = [A, B], 0 ≤ A ≤ B, with B ≤ 100 when compositions may be drawn, and given to the curves in the order drawn. A plot with more curves than the words of the list or the integers of the interval is skipped and listed in `failed.csv`; the config check warns when `curve-count` can draw that many curves.

The `label` column holds the new name wherever the name is drawn.
