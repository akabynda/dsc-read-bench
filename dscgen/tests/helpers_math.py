"""Independent numerical predicates shared by mutator tests."""
import math


def is_round(step):
    mantissa = step / 10 ** math.floor(math.log10(step) + 1e-9)
    return any(math.isclose(mantissa, d, rel_tol=1e-9) for d in (1, 2, 2.5, 5))
