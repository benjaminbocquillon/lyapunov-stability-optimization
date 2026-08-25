from __future__ import annotations

from numbers import Integral

import numpy as np


def rectangular_grid(limit=1.0, resolution=21):
    if isinstance(resolution, bool) or not isinstance(resolution, Integral):
        raise TypeError("resolution must be an odd integer.")
    resolution = int(resolution)
    if resolution < 3 or resolution % 2 == 0:
        raise ValueError("resolution must be an odd integer >= 3 so the origin is sampled exactly.")
    limit = float(limit)
    if not np.isfinite(limit) or limit <= 0.0:
        raise ValueError("limit must be finite and strictly positive.")

    axes = np.linspace(-limit, limit, resolution)
    X1, X2 = np.meshgrid(axes, axes, indexing="ij")
    points = np.column_stack([X1.ravel(), X2.ravel()])
    return axes, X1, X2, points
