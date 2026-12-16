"""Step R: geofence for the HITL runs (user rule, 4 Nov 2026: extend the fence, never disable it).

From the exported routes (hil/export_plans.py): GF_MAX_HOR_DIST = largest horizontal distance from home x 1.2,
rounded up to 50 m; GF_MAX_VER_DIST = highest altitude above home + 20 m, capped at 120 m; GF_ACTION stays 3 (RTL).
A fence breach in HITL is recorded and reported as a result. Restore all parameters from the backup afterwards.

  python3 -m hil.fence <plans dir> [--out fence.json]
"""
import argparse
import glob
import json
import math
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plans")
    ap.add_argument("--out")
    a = ap.parse_args()
    hor = ver = 0.0
    worst = {}
    for f in sorted(glob.glob(os.path.join(a.plans, "*.npz"))):
        P = np.load(f, allow_pickle=True)["P"]
        h = float(np.hypot(*(P[:, :2] - P[0, :2]).T).max())
        v = float(np.abs(P[:, 2] - P[0, 2]).max())
        if h > hor:
            hor, worst["hor"] = h, os.path.basename(f)
        if v > ver:
            ver, worst["ver"] = v, os.path.basename(f)
    gf = dict(GF_MAX_HOR_DIST=50 * math.ceil(1.2 * hor / 50), GF_MAX_VER_DIST=min(120, math.ceil(ver + 20)),
              GF_ACTION=3, max_hor_m=round(hor, 1), max_ver_m=round(ver, 1), worst=worst,
              capped=ver + 20 > 120)
    json.dump(gf, open(a.out or os.path.join(a.plans, "fence.json"), "w"), indent=1)
    print(json.dumps(gf))


if __name__ == "__main__":
    main()
