import math
import random

import numpy as np
from numba import njit

from evolution.world import libm


@njit
def _both(angles):
    out = np.empty((len(angles), 2))
    for i in range(len(angles)):
        out[i, 0] = libm.cos(angles[i])
        out[i, 1] = libm.sin(angles[i])
    return out


def test_sin_and_cos_of_one_angle_match_the_math_module():
    rng = random.Random(1)
    # 0.717316082980835: sin through a merged sincos is an ulp off on macOS
    angles = [0.717316082980835] + [rng.uniform(-10.0, 10.0) for _ in range(20000)]
    out = _both(np.array(angles))
    assert [(math.cos(a), math.sin(a)) for a in angles] == [tuple(row) for row in out.tolist()]
