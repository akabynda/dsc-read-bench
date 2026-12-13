# 99 `inset-other`: inset of other data

The inset shows other data on its own labelled axes, for example Time (h) and ΔH (J/g). With `data` set to `points`, four to eight points scatter around a random straight line. With `line`, three random Gaussian bumps on a constant level form a smooth curve. The inset's width and height are the same fraction `size` of the plot dimensions, 0 < `size` < 1/2.

At export resolution a grid marks lines, text and legends on the final axes, including strip contents and earlier insets with their numbers and labels. Crowded tick numbers are staggered without dropping values. The chosen corner covers the fewest marked cells for the full inset including numbers and labels. Ties favor fewer numbers within 1 pt of a curve, then random order. The inset adds no label rows. Points beneath it are flagged as covered.
