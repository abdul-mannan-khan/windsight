"""QES-Winds planner-map library every 5 deg (slot A: Planner map library).

    python3 qes_library.py <release sim dir> <out dir> [--cities procedural,london,manhattan] [--step 5]

Uses the release's own sim/qes_tools.py (inputs, qesWinds, convert) unchanged. qesWinds is QES-Public dced7ec with
one bounds-check patch (vast/qes_streetcanyon_bounds.patch): its street-canyon parameterization indexes cells
outside the domain for buildings next to the domain edge, which crashes some directions and silently corrupts others. Each direction is solved and converted
on its own and its NetCDF output is deleted right after, so the disk holds one raw field at a time.
Writes <out>/<city>/qes_thXXX.npz, convert_report.json, meta.json, and <out>/status.json after every direction.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

CITY_SPEC = {"procedural": "procedural", "london": "../data/cities/london.npz",
             "manhattan": "../data/cities/manhattan.npz"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("out")
    ap.add_argument("--cities", default="procedural,london,manhattan")
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--solver", type=int, default=2)
    a = ap.parse_args()
    sim, out = os.path.abspath(a.sim), os.path.abspath(a.out)
    os.chdir(sim)                       # the release's relative city paths start in sim/
    sys.path.insert(0, sim)
    import qes_tools as Q
    dirs = list(range(0, 360, a.step))
    cities = a.cities.split(",")
    total, done, t0 = len(dirs) * len(cities), 0, time.time()
    status = {}

    def save(state, msg=""):
        json.dump(dict(state=state, msg=msg, done=done, total=total, elapsed_s=round(time.time() - t0),
                       cities=status, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                  open(os.path.join(out, "status.json"), "w"), indent=1)

    os.makedirs(out, exist_ok=True)
    for c in cities:
        co = os.path.join(out, c)
        Q.inputs(CITY_SPEC[c], co, dirs)
        report = {}
        rp = os.path.join(co, "convert_report.json")
        if os.path.exists(rp):
            report = json.load(open(rp))
        for th in dirs:
            npz = os.path.join(co, f"qes_th{th:03d}.npz")
            if os.path.exists(npz):
                done += 1
                continue
            base = os.path.join(co, f"th{th:03d}")
            U, rep = solve(Q, c, co, th, base, a.solver, None)
            import numpy as np
            np.savez_compressed(npz, U=U.astype(np.float32), U_run=Q.U_RUN, source=f"th{th:03d}")
            report.update(rep)
            json.dump(report, open(rp, "w"), indent=1)
            for f in glob.glob(base + "_*.nc"):          # any other QES output of this direction
                os.remove(f)
            done += 1
            status[c] = len(glob.glob(os.path.join(co, "qes_th*.npz")))
            save("RUNNING", f"{c} {th}")
        status[c] = len(glob.glob(os.path.join(co, "qes_th*.npz")))
    save("DONE")


def solve(Q, c, co, th, base, solver, ddeg):
    """Run QES for one direction (optionally offset by ddeg in the XML's meteorological direction) and convert it.
    Returns (U, report)."""
    import numpy as np
    tag = "" if ddeg is None else f"_off{ddeg:+.1f}"
    tmp = os.path.join(co, f"_tmp{th:03d}{tag}")
    os.makedirs(tmp, exist_ok=True)
    shutil.copy(os.path.join(co, "meta.json"), tmp)
    xml = base + ".xml"
    if ddeg is not None:
        met = (270.0 - th + ddeg) % 360.0
        txt = open(xml).read()
        import re
        txt = re.sub(r"<direction>[^<]*</direction>", f"<direction>{met:.1f}</direction>", txt)
        xml = os.path.join(tmp, f"th{th:03d}.xml")
        open(xml, "w").write(txt)
    out = os.path.join(tmp, f"th{th:03d}")
    try:
        with open(base + tag + ".log", "w") as log:
            subprocess.run(["qesWinds", "-q", xml, "-s", str(solver), "-o", out],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        for f in glob.glob(os.path.join(tmp, "*.nc")):
            if not f.endswith("_windsOut.nc"):
                os.remove(f)
        Q.convert(CITY_SPEC[c], tmp)
        U = np.load(os.path.join(tmp, f"qes_th{th:03d}.npz"))["U"].astype(float)
        rep = json.load(open(os.path.join(tmp, "convert_report.json")))
        return U, rep
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
