"""Candidate plans, their dispatch-time features, and their flights (Candidate plans).

All planning and flying is done by the released planner (mission.build_reference / mission.run_mission, planner
'wind', controller 'dob'), unchanged. Candidates differ only through the planner's own settings:
  default      : the planner's own choice (all layers, full speed set)              = C1 / arm B0
  z<layer>_opt : ALTITUDES restricted to one layer, full speed set
  z<layer>_cau : one layer, speed set capped at the largest speed <= 0.8 x the opt candidate's top speed
                 (0.8 x the largest speed of the set when the opt candidate is refused)
Duplicates (identical plan) are kept once, under the first name.
"""
import contextlib
import json

import numpy as np

from phaseN import wad
from phaseN.missions import customers
from phaseN.winds import ti_many

wad.load()
import mission as M                                   # noqa: E402  (released simulator)
import run_experiments as RX                          # noqa: E402

_DEFAULTS = {k: getattr(M, k) for k in RX.PLANNER_KEYS if hasattr(M, k)}   # module defaults of the pinned commit
from quadrotor import Params, trim_tilt_many          # noqa: E402

LAYERS = (20.0, 35.0, 50.0)
FULL_SPEEDS = (4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0)
CAUTIOUS = 0.8
STEP = 4.0      # m, feature sampling along the route


def make_city(name):
    if name == "procedural":
        from city import City
        return City()
    from osm_city import OSMCity
    return OSMCity(wad.city_raster(name))


def setup(name):
    """Install the release's own v3.0 settings for this city (configs/gate/gate_<city>.yaml through its
    apply_config: CLEAR_H, gust gate, tilt limits, gust model), then this study's depot and 60 customers.
    Returns (city, Params)."""
    import yaml
    for k, v in _DEFAULTS.items():          # a config only sets its own keys; start every city from the defaults
        setattr(M, k, v)
    with open(wad.gate_config(name)) as f:
        RX.apply_config(yaml.safe_load(f))
    depot, cust = customers(name)
    M.DEPOT, M.CUSTOMERS = depot, cust
    return make_city(name), Params()


@contextlib.contextmanager
def settings(alts, speeds):
    old = (M.ALTITUDES, M.SPEEDS_FINE)
    M.ALTITUDES, M.SPEEDS_FINE = tuple(alts), tuple(speeds)
    try:
        yield
    finally:
        M.ALTITUDES, M.SPEEDS_FINE = old


_SHARED = {}                      # planner cost tables of the current mission, per speed set (pure cache)
_ORIG_PLAN_LEG = M.plan_leg


def _plan_leg_shared(city, wind, a, b, z_from, z_to, mass, planner_mode, cache, *rest):
    # the release keys its per-mission planner cache by (z, v, mass, ...) but not by the speed set, so the shared
    # cache is kept per speed set; within one set the planners are identical, so results do not change
    shared = _SHARED.setdefault((id(wind), tuple(M.SPEEDS_FINE)), {})
    return _ORIG_PLAN_LEG(city, wind, a, b, z_from, z_to, mass, planner_mode, shared, *rest)


_MAPS = {}                        # wrapped planning map per input map (kept alive, so cache keys stay unique)


def _planning_map(pw):
    if id(pw) not in _MAPS:
        if hasattr(M, "planning_wind"):
            m = M.planning_wind(pw, "wind")
        elif M.WIND_MARGIN:
            m = M.ScaledWind(pw, 1.0 + M.WIND_MARGIN)
        else:
            m = pw
        _MAPS[id(pw)] = (pw, m)
    return _MAPS[id(pw)][1]


def reset_cache():
    _SHARED.clear()
    _MAPS.clear()


def plan(city, pw, cust, P, alts, speeds, share=True):
    """(ref, pred, None) or (None, None, reason).
    The release applies its wind margin / gust inflation to the planner's map before build_reference (in
    run_mission); the same step is applied here: planning_wind() in v3.0, the WIND_MARGIN scaling in 2a61115."""
    pw = _planning_map(pw)
    with settings(alts, speeds):
        M.plan_leg = _plan_leg_shared if share else _ORIG_PLAN_LEG
        try:
            ref, pred = M.build_reference(city, pw, M.CUSTOMERS[cust], "wind", P)
            return ref, pred, None
        except M.MissionRejected as e:
            return None, None, str(e)
        finally:
            M.plan_leg = _ORIG_PLAN_LEG


def cautious_speeds(top):
    cap = max([s for s in FULL_SPEEDS if s <= CAUTIOUS * top] or [FULL_SPEEDS[0]])
    return tuple(s for s in FULL_SPEEDS if s <= cap)


def candidate_specs(city, pw, cust, P):
    """List of dicts: name, alts, speeds, pred (or None) and reject reason."""
    reset_cache()
    specs = []
    ref, pred, why = plan(city, pw, cust, P, LAYERS, FULL_SPEEDS)
    specs.append(dict(name="default", alts=LAYERS, speeds=FULL_SPEEDS, ref=ref, pred=pred, reject=why))
    for z in LAYERS:
        ref, pred, why = plan(city, pw, cust, P, (z,), FULL_SPEEDS)
        specs.append(dict(name=f"z{int(z)}_opt", alts=(z,), speeds=FULL_SPEEDS, ref=ref, pred=pred, reject=why))
        top = max(pred["v_max_out"], pred["v_max_back"]) if pred else max(FULL_SPEEDS)
        sp = cautious_speeds(top)
        r2, p2, w2 = plan(city, pw, cust, P, (z,), sp)
        specs.append(dict(name=f"z{int(z)}_cau", alts=(z,), speeds=sp, ref=r2, pred=p2, reject=w2))
    reset_cache()
    seen, out = {}, []
    for s in specs:
        key = M.plan_json(s["pred"]) if s["pred"] else None
        if key is not None and key in seen:
            continue
        if key is not None:
            seen[key] = s["name"]
        out.append(s)
    return out


def _leg_samples(pts, z, speeds):
    """Points every STEP m along a 2-D polyline at height z, with the ground velocity of each point."""
    P, V = [], []
    sp = np.broadcast_to(np.asarray(speeds, float), (len(pts) - 1,))
    for a, b, v in zip(pts[:-1], pts[1:], sp):
        d = np.asarray(b, float) - np.asarray(a, float)
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        u = d / L
        n = max(int(np.ceil(L / STEP)), 1)
        for t in (np.arange(n) + 0.5) / n:
            P.append([*(np.asarray(a) + t * d), z])
            V.append([*(v * u), 0.0])
    return np.array(P), np.array(V)


def features(pred, pw, P):
    """Dispatch-time features of a candidate on the planner's map (never the truth)."""
    f = {"E_pred_Wh": (pred["E_pred_out"] + pred["E_pred_back"]) / 3600.0}
    for leg, mass in (("out", P.m_frame + P.m_payload), ("back", P.m_frame)):
        pts = np.asarray(pred[f"path_{leg}"], float)
        X, Vg = _leg_samples(pts, pred[f"z_{leg}"], pred[f"speeds_{leg}"])
        W = pw.mean_many(X)
        ti = ti_many(pw, X)
        sp = np.linalg.norm(W[:, :2], axis=1)
        vhat = Vg[:, :2] / np.maximum(np.linalg.norm(Vg[:, :2], axis=1, keepdims=True), 1e-9)
        head = -np.sum(W[:, :2] * vhat, axis=1)                       # + = headwind
        cross = np.abs(vhat[:, 0] * W[:, 1] - vhat[:, 1] * W[:, 0])
        tilt = trim_tilt_many(Vg, W, mass, P)
        sig = ti * np.linalg.norm(W, axis=1)                          # sigma = TI |U| (released gust model)
        gust = W.copy()
        gust[:, :2] -= 2.0 * sig[:, None] * vhat                      # 2-sigma gust against the flight direction
        tilt_g = trim_tilt_many(Vg, gust, mass, P)
        f.update({f"{leg}_len": float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))),
                  f"{leg}_z": float(pred[f"z_{leg}"]), f"{leg}_v_mean": float(pred[f"v_{leg}"]),
                  f"{leg}_v_max": float(pred[f"v_max_{leg}"]), f"{leg}_a_scale": float(pred[f"a_scale_{leg}"]),
                  f"{leg}_wind_mean": float(sp.mean()), f"{leg}_wind_max": float(sp.max()),
                  f"{leg}_head_max": float(head.max()), f"{leg}_cross_max": float(cross.max()),
                  f"{leg}_w_min": float(W[:, 2].min()), f"{leg}_w_max": float(W[:, 2].max()),
                  f"{leg}_ti_mean": float(ti.mean()), f"{leg}_ti_max": float(ti.max()),
                  f"{leg}_tilt_max": float(tilt.max()), f"{leg}_tilt_gust_max": float(tilt_g.max())})
    return f


def truth_steady_tilt(pred, truth, P):
    """LABEL ONLY (never a model input): max steady tilt along the planned cruise legs in the PALM mean wind at the
    true inflow, with each leg's mass (same sampling as features())."""
    out = 0.0
    for leg, mass in (("out", P.m_frame + P.m_payload), ("back", P.m_frame)):
        X, Vg = _leg_samples(np.asarray(pred[f"path_{leg}"], float), pred[f"z_{leg}"], pred[f"speeds_{leg}"])
        out = max(out, float(trim_tilt_many(Vg, truth.mean_many(X), mass, P).max()))
    return out


def safe_label(r, steady_tilt_truth):
    """Step slot A: delivered (the release's own success: finished, no collision, max tracking error < 10 m,
    energy within the battery) AND no rotor saturation AND steady tilt in the truth <= the v3.0 TILT_LIMIT."""
    return bool(r.get("success") and not r.get("error") and float(r.get("sat_frac", 1.0)) == 0.0
                and steady_tilt_truth <= M.TILT_LIMIT)


def fly(city, truth, pw, U, theta, cust, P, spec, seed):
    """Fly one candidate in the truth wind with the released run_mission. Its planning step is given the
    candidate's already-built reference (identical to re-planning, which is deterministic, but not repeated);
    the flown plan is checked against the candidate."""
    orig = M.build_reference
    M.build_reference = lambda *a, **k: (spec["ref"], spec["pred"])
    try:
        with settings(spec["alts"], spec["speeds"]):
            r = M.run_mission(U, theta, cust, "wind", "dob", seed, city=city, wind=truth, P=P, plan_wind=pw)
    finally:
        M.build_reference = orig
    if spec["pred"] is not None and r.get("plan") != M.plan_json(spec["pred"]):
        raise RuntimeError(f"flown plan differs from candidate {spec['name']}")
    return r


def plan_record(pred):
    return M.plan_json(pred) if pred else ""


def json_speeds(speeds):
    return json.dumps(list(speeds))
