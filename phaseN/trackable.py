"""Trackability re-timing (Step W): keep a reference's path, slow it down where it asks more than the flight
controller's configured envelope allows.

Limits are the X500 rig's PX4 values during HIL (hil/results_airsim/2026-11-10/jetson/rig/params_now_hitl_idx.params):
MPC_XY_VEL_MAX 20 m/s, MPC_Z_VEL_MAX_UP / _DN 3 m/s, MPC_ACC_HOR 3 m/s^2, MPC_ACC_UP_MAX 4 m/s^2,
MPC_ACC_DOWN_MAX 3 m/s^2. A reference passes the check when its own velocity and acceleration samples (the planner's
analytic V and A, simulator frame, z up) are within every limit. The re-timing aims at MARGIN x each limit.

Method: a time warp t -> tau with d tau / dt = s(t) >= 1 (s = 1 where nothing is exceeded, e.g. hovers). The path P is
unchanged; V' = V / s and A' = A / s^2 - V s_dot / s^3 (exact for the warp). Where a limit is still exceeded, s is
raised there (by the velocity ratio, or the square root of the acceleration ratio), smoothed over 1 s, and the warp is
rebuilt, until the check passes (if the loop stalls, one exact uniform stretch of the whole warp finishes it). Events (drop, land) are mapped through the warp.
"""
import numpy as np

LIMITS = dict(vh=20.0, vz_up=3.0, vz_dn=3.0, ah=3.0, az_up=4.0, az_dn=3.0)
MARGIN = 0.9
DT = 0.05


def ratios(V, A, lim=LIMITS, k=1.0):
    """Per-sample ratio of each demand to k x its limit."""
    vh = np.hypot(V[:, 0], V[:, 1]) / (k * lim["vh"])
    vz = np.where(V[:, 2] >= 0, V[:, 2] / (k * lim["vz_up"]), -V[:, 2] / (k * lim["vz_dn"]))
    ah = np.hypot(A[:, 0], A[:, 1]) / (k * lim["ah"])
    az = np.where(A[:, 2] >= 0, A[:, 2] / (k * lim["az_up"]), -A[:, 2] / (k * lim["az_dn"]))
    return vh, vz, ah, az


def check(ref, lim=LIMITS):
    """(passes, worst demand / limit per kind) on the reference's own V and A samples."""
    r = [float(x.max()) for x in ratios(np.asarray(ref.V, float), np.asarray(ref.A, float), lim)]
    return all(x <= 1.0 + 1e-9 for x in r), dict(zip(("vh", "vz", "ah", "az"), r))


def _smooth(x, n):
    k = np.hanning(2 * n + 1)
    k /= k.sum()
    return np.convolve(np.pad(x, n, mode="edge"), k, mode="valid")


def _build(ref, t, P, tg, sg, V2, A2):
    tau_g = np.concatenate([[0.0], np.cumsum(0.5 * (sg[1:] + sg[:-1]) * np.diff(tg))])
    new = object.__new__(type(ref))
    new.t, new.P, new.V, new.A = np.interp(t, tg, tau_g), P.copy(), V2, A2
    new.T_end = float(np.interp(ref.T_end, tg, tau_g))
    new.events = [(float(np.interp(te, tg, tau_g)), name) for te, name in ref.events]
    return new


def retime(ref, lim=LIMITS, margin=MARGIN, iters=200):
    """New Reference (same class, same path) and a report dict."""
    t, P = np.asarray(ref.t, float), np.asarray(ref.P, float)
    V, A = np.asarray(ref.V, float), np.asarray(ref.A, float)
    tg = np.arange(0.0, t[-1] + DT, DT)                    # uniform grid that carries the slow-down factor s
    sg = np.ones_like(tg)
    for it in range(iters):
        s = np.interp(t, tg, sg)
        sdot = np.interp(t, tg, np.gradient(sg, tg))
        V2 = V / s[:, None]
        A2 = A / s[:, None] ** 2 - V * (sdot / s ** 3)[:, None]
        vh, vz, ah, az = ratios(V2, A2, lim, margin)
        need = np.maximum.reduce([vh, vz, np.sqrt(ah), np.sqrt(az)])
        if need.max() <= 1.0:
            break
        bump = np.ones_like(tg)                            # worst need per grid cell
        idx = np.clip(np.round(t / DT).astype(int), 0, len(tg) - 1)
        np.maximum.at(bump, idx, need)
        sg = np.maximum(sg, _smooth(sg * np.maximum(1.0, bump), int(1.0 / DT)))
    new = _build(ref, t, P, tg, sg, V2, A2)
    ok, worst = check(new, lim)
    c = 1.0
    if not ok:
        # Fallback when the loop stalls with a demand still above a limit (the warp's own s_dot term can hold it
        # there): take V, A from the final warp, then stretch the whole warp uniformly by the smallest c that meets
        # every limit. Exact for every sample (V -> V / c, A -> A / c^2, no extra s_dot term). Only used when the
        # check fails, so references that pass are unchanged.
        s = np.interp(t, tg, sg)
        sdot = np.interp(t, tg, np.gradient(sg, tg))
        V2 = V / s[:, None]
        A2 = A / s[:, None] ** 2 - V * (sdot / s ** 3)[:, None]
        vh, vz, ah, az = ratios(V2, A2, lim)
        c = float(max(1.0, vh.max(), vz.max(), np.sqrt(ah.max()), np.sqrt(az.max()))) * (1 + 1e-6)
        new = _build(ref, t, P, tg, sg * c, V2 / c, A2 / c ** 2)
        ok, worst = check(new, lim)
    return new, dict(iters=it + 1, T_old=float(ref.T_end), T_new=new.T_end, passes=ok, worst=worst,
                     worst_before=check(ref, lim)[1], uniform_stretch=c)
