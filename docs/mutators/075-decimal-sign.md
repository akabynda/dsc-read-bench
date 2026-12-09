# 75 `decimal-sign`: comma in numbers

Every number on the figure has a comma instead of the point before its fraction: the tick numbers and the offset text of every axes (for example "+1,25e1"), the title (in a list the numbers are separated by "; "), and every text written through `scene.number`, whatever the stage of the mutator that writes it, since this one runs first in the layout stage. A formatter another mutator set on an axes keeps working, with the comma. No parameters.
