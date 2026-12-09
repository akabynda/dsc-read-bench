# 56 `y-title-visible`: what the vertical label holds

What stands in the label of the vertical axis is drawn from `shown`: name and unit, name only, or nothing. The exo note stays where the label was, so "nothing" leaves the note alone in the label.

The label rows keep `y_unit`, the unit of the numbers, even when the label does not show it, and the column `y_label_shows` holds the drawn option (empty when the mutator is off).
