"""Step V item 4 (video only): this paper's city model as boxes for an AirSim replay scene.

Raster cities: the release's 1 m height raster, max-pooled to RES m and rounded up to STEP m heights, merged greedily
into rectangles of equal height (rows first, then equal runs stacked). Procedural city: its own building list.
Returns boxes (x0, y0, x1, y1, h) in the city frame (x east, y north, metres).
"""
import numpy as np

RES, STEP, H_MIN = 4.0, 3.0, 2.0


def boxes(city):
    if not hasattr(city, "height_map") or len(getattr(city, "buildings", [])):
        return [tuple(map(float, b)) for b in city.buildings]
    xs, H = city.height_map(RES)
    Q = np.where(H > H_MIN, np.ceil(H / STEP) * STEP, 0.0)
    n = Q.shape[0]
    used = np.zeros_like(Q, bool)
    out = []
    for i in range(n):
        for j in range(n):
            h = Q[i, j]
            if h == 0 or used[i, j]:
                continue
            j1 = j
            while j1 + 1 < n and Q[i, j1 + 1] == h and not used[i, j1 + 1]:
                j1 += 1
            i1 = i
            while i1 + 1 < n and np.all(Q[i1 + 1, j:j1 + 1] == h) and not used[i1 + 1, j:j1 + 1].any():
                i1 += 1
            used[i:i1 + 1, j:j1 + 1] = True
            out.append((i * RES, j * RES, (i1 + 1) * RES, (j1 + 1) * RES, float(h)))   # H[ix, iy]: i = x, j = y
    return out
