# 73 `legend-frame`: frame of the legend

With a legend, a lone curve's too (a curve without a name is named as `name-place` names it), the legend's frame, matplotlib's rounded light gray one in the base, is drawn from `frame`. Options are `none`, `thin gray` (a line of 0.8 points, half gray) and `thin black` (0.8 points, black). The `corners` are `square` or `rounded` (matplotlib's rounded box). A plot without a legend is unchanged.

A drawn edge is opaque. Without [text-backing](074-text-backing.md), a framed legend keeps the base face and `none` hides the entire box. With text backing, `none` hides only the edge and the white face takes the selected density.
