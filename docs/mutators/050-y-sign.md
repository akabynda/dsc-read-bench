# 50 `y-sign`: vertical numbers growing down

Every number of the vertical axis is printed with the other sign, and the axis runs the other way, so the numbers grow downward and the drawing does not change. The mutator has no parameters besides `on` and `p`.

The limit columns `ylim0`, `ylim1` and `event_y` are in the printed numbers (`ylim0` at the bottom edge, now the larger); the column `y_sign` is −1, and with item 49 the sign is turned after the offset is added, so a value v is printed as −(v + `y_offset`).
