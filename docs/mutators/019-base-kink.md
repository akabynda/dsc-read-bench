# 19 `base-kink`: another slope after the peak

After each peak the baseline has another slope: a straight line, zero at the peak's top, is added, rising or falling (random, for each peak) by `kink` = [A, B] times the peak's height over the window's width, with 0 ≤ A ≤ B. It grows with the share of the peak's area passed in the order of recording (cold to hot on heating, hot to cold on cooling), so there is no jump. Steps get none.
