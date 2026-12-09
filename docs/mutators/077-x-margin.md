# 77 `x-margin`: margins left and right of the curves

The temperature axis reaches beyond each edge of the temperature window by a share of the window's width, drawn from `margin` = [A, B], with 0 ≤ A ≤ B, once for the left side and once for the right (0.05 each in the base). The limits follow the window, not the drawn curves, so curves that end inside the window keep the margins measured from its edges. A plot whose temperature axis would start below 0 K is skipped and listed in `failed.csv`.
