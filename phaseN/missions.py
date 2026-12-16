"""Mission sampling for Phase N (section Missions). Deterministic given (city, seed)."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CITIES = ("london", "manhattan", "procedural")
LES_DIRS = {      # PALM truth directions per city (Step B: 17 of 24 fields)
    "procedural": (0, 45, 90, 135, 180, 225, 270, 315),
    "london": (0, 45, 135, 180, 225),
    "manhattan": (45, 135, 225, 315),
}
S6_DIRS = {"london": (90, 270, 315), "manhattan": (0, 90, 180, 270)}   # supplementary test S6, only if rerun
SEEDS = {"train": [41], "cal": [42, 43, 44, 45, 46], "test": [47], "conf": [51]}   # conf: Step AT (24 Nov), unused until then
N = {"train": 2000, "cal": 400, "test": 1000, "conf": 1000}
CITY_OFFSET = {"london": 0, "manhattan": 1000, "procedural": 2000}   # distinct streams per city


def customers(city):
    with open(os.path.join(HERE, "..", "out", f"customers_{city}.json")) as f:
        d = json.load(f)
    return np.array(d["depot"], float), [np.array(c, float) for c in d["customers"]]


def _trunc_normal(rng, sd, lim):
    while True:
        x = rng.normal(0.0, sd)
        if abs(x) <= lim:
            return x


def sample(city, seed, n, dirs=None, u_range=(8.0, 16.0)):
    """n missions: true (U, theta), forecast (U_f, theta_f), customer, flight seed."""
    dirs = LES_DIRS[city] if dirs is None else tuple(dirs)
    rng = np.random.default_rng([seed, CITY_OFFSET[city]])
    _, cust = customers(city)
    out = []
    for i in range(n):
        th = float(rng.choice(dirs))
        U = float(rng.uniform(*u_range))
        e_th = _trunc_normal(rng, 15.0, 40.0)
        e_U = _trunc_normal(rng, 0.15, 0.35)
        out.append(dict(city=city, set_seed=seed, idx=i, theta=th, U=U,
                        theta_f=(th + e_th) % 360.0, U_f=U * (1.0 + e_U), e_theta=e_th, e_U=e_U,
                        customer=int(rng.integers(len(cust))), flight_seed=int(seed * 100000 + i)))
    return out


T1_N = {"london": 333, "manhattan": 333, "procedural": 334}   # T1 label noise: first missions of each training set
T1_SEED_SHIFT = 50000                                          # second flight seed = flight_seed + 50,000
SPLITS = ("train", "cal", "test", "s6", "t1", "t3", "t5u", "conf")


def split(city, name):
    """Mission list of a split (Missions; Step B for S6; Step C for T1, T3, T5-U)."""
    if name == "s6":      # 200 missions per rerun direction, seed 48
        return [m for d in S6_DIRS.get(city, ()) for m in sample(city, 48, 200, dirs=(d,))]
    if name == "t1":      # same missions as train, re-flown with a second flight seed
        return [dict(m, flight_seed=m["flight_seed"] + T1_SEED_SHIFT, t1_of=m["flight_seed"])
                for m in sample(city, 41, T1_N[city])]
    if name == "t3":      # few-example transfer pool, 100 missions, seed 49
        return sample(city, 49, 100)
    if name == "t5u":     # wind beyond the training range, 200 missions, U ~ U[17, 20] m/s, seed 50
        return sample(city, 50, 200, u_range=(17.0, 20.0))
    return [m for s in SEEDS[name] for m in sample(city, s, N[name])]
