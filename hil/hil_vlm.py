"""Step R, step 4: fly the VLM-chosen routes of one city in PX4 HITL (Jetson companion + Pixhawk 6C).

Runs the released HIL loop (wind-aware-delivery v3.0 hil/hil_run.py, from the fixed-commit export of phaseN/wad.py,
unchanged) with two of its functions replaced:
  load_env : this study's city, depot, customers and the release's v3.0 gate settings (phaseN.candidates.setup);
  plan_job : the precomputed reference of the chosen candidate (hil/export_plans.py) and the PALM truth wind at the
             mission's true inflow (phaseN.winds.truth_wind), instead of planning on the companion computer.
The Dryden gust seed is the mission's flight seed, as in the pure-simulation flight. The 'planner' column of the HIL
summary holds the mission key, so every HIL row joins its simulation row.

PROPELLERS OFF, USB POWER ONLY: HITL arms the outputs.

  python3 -m hil.hil_vlm --city london --selection selection.json --plans plans --les les/london --out results/london
  python3 -m hil.hil_vlm ... --dry-run          # load every plan and wind field, no flight controller
"""
import argparse
import json
import os
import sys
import time

from phaseN import wad, winds

wad.load()
sys.path.insert(0, os.path.join(wad.ROOT, "hil"))
import hil_run as H                                   # noqa: E402  (released HIL loop, v3.0)
from phaseN import candidates as C                    # noqa: E402
from hil.export_plans import load_ref                 # noqa: E402

_S = {}


def load_env(config):
    if "city" not in H._ENV:
        city, _ = C.setup(_S["city"])
        H._ENV.update(config=config, cfg={}, city=city)
    return H._ENV["cfg"], H._ENV["city"]


def plan_job(U, theta, customer, planner, config=None):
    _, city = load_env(config)
    t0 = time.time()
    truth = winds.truth_wind(city, U, theta, _S["les"])
    t_wind = time.time() - t0
    ref, pred, meta = load_ref(os.path.join(_S["plans"], planner + ".npz"))
    if meta["key"] != planner:
        raise RuntimeError(f"plan file {planner}: key {meta['key']}")
    return dict(city=city, wind=truth, ref=ref, pred=pred, t_plan=0.0, t_wind=t_wind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--les", required=True, help="PALM truth files of this city (qes_thXXX.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="/dev/ttyACM0")
    ap.add_argument("--warmup", type=float, default=40.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    _S.update(city=a.city, plans=os.path.abspath(a.plans), les=os.path.abspath(a.les))
    H.load_env, H.plan_job, H.CONFIG = load_env, plan_job, None
    load_env(None)                                    # depot, customers and gust settings in this process too
    ms = [m for m in json.load(open(a.selection))["missions"] if m["city"] == a.city]
    done = set()
    summ = os.path.join(a.out, "hil_summary.csv")
    if os.path.exists(summ):                          # resume: skip missions already recorded
        import csv
        done = {r["planner"] for r in csv.DictReader(open(summ))}
    missions = [(m["U"], m["theta"], m["customer"], m["key"], m["flight_seed"]) for m in ms if m["key"] not in done]
    print(f"{a.city}: {len(ms)} selected, {len(done)} already flown, {len(missions)} to fly", flush=True)
    if a.dry_run:
        for U, th, cu, key, seed in missions:
            r = plan_job(U, th, cu, key)
            print(f"{key}: T_ref {r['ref'].T_end:.1f} s, wind file {r['wind'].source}", flush=True)
        return
    import signal
    from pymavlink import mavutil
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        H.run(a, missions, a.out)
    finally:                                          # never leave PX4 armed when the script ends
        m = mavutil.mavlink_connection(a.dev, baud=921600, source_system=255, source_component=190)
        for _ in range(5):
            m.mav.command_long_send(1, 1, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 0, 21196, 0, 0, 0, 0, 0)
            time.sleep(0.1)


if __name__ == "__main__":
    main()
