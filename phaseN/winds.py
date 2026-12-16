"""Wind fields for Phase N.

truth  : the PALM LES dataset (mean U and turbulence intensity both from the LES) at the TRUE inflow.
plan   : QES-Winds at the FORECAST inflow, from a library precomputed every LIB_STEP deg; the planner's map is
         never a PALM field, so the truth is never a member of the planner's map set.
Both use the file layout qes_thXXX.npz (U[nx, ny, nz, 3], U_run; LES files also TI, SIG, TKE) and are scaled
linearly with the inflow speed (neutral, Reynolds-number independent flow).
"""
import glob
import os

import numpy as np

from phaseN import wad

wad.load()
from wind import WindField  # noqa: E402  (released simulator)

LIB_STEP = 5.0   # deg, QES forecast library resolution (slot A)


def available_dirs(folder):
    return sorted(int(os.path.basename(f)[6:9]) for f in glob.glob(os.path.join(folder, "qes_th*.npz")))


def nearest_dir(theta, dirs):
    d = np.asarray(dirs, float)
    diff = np.abs((d - theta + 180.0) % 360.0 - 180.0)
    return int(d[np.argmin(diff)])


class FileWind(WindField):
    """Mean wind from a qes_thXXX.npz file; TI from the file (LES) or from the analytical model (QES)."""

    def __init__(self, city, U_ref, theta_file, folder, use_file_ti, **kw):
        super().__init__(city, U_ref, float(theta_file), **kw)
        f = os.path.join(folder, f"qes_th{int(theta_file) % 360:03d}.npz")
        d = np.load(f)
        if d["U"].shape != self.U.shape:
            raise ValueError(f"{f}: grid {d['U'].shape} != simulator grid {self.U.shape}")
        self.U = d["U"].astype(float) * (U_ref / float(d["U_run"]))
        if use_file_ti:
            if "TI" not in d:
                raise ValueError(f"{f}: no TI (not an LES file)")
            self.TI = np.minimum(d["TI"].astype(float), 1.0)
        self.source = f


def truth_wind(city, U, theta, les_dir):
    """PALM at the true inflow; theta must be one of the LES directions."""
    if int(theta) not in available_dirs(les_dir):
        raise ValueError(f"no LES field for theta={theta} in {les_dir}")
    return FileWind(city, U, int(theta), les_dir, use_file_ti=True)


def plan_wind(city, U_f, theta_f, qes_dir):
    """QES at the forecast: nearest library direction (LIB_STEP grid), speed scaled to U_f."""
    th = nearest_dir(theta_f, available_dirs(qes_dir))
    return FileWind(city, U_f, th, qes_dir, use_file_ti=False), th


def ti_many(w, pts):
    """Turbulence intensity at points (nearest cell; for features only)."""
    pts = np.asarray(pts, float)
    i = np.clip((pts[:, 0] / w.res).astype(int), 0, w.TI.shape[0] - 1)
    j = np.clip((pts[:, 1] / w.res).astype(int), 0, w.TI.shape[1] - 1)
    k = np.clip(np.round(pts[:, 2] / w.dz).astype(int), 0, w.TI.shape[2] - 1)
    return w.TI[i, j, k]
