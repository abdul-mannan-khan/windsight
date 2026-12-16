#!/usr/bin/env python3
"""Step V item 4 (video only): replay a logged HIL mission in AirSim Blocks with this paper's city added as boxes.

The HIL scene was the flat Blocks map (the city lived only in the Python model), so for the video the logged poses
(air_wind.py log, AirSim ground truth every 0.05 s) are replayed in a separate AirSim run: SimpleFlight vehicle with
PhysicsEngineName = ExternalPhysicsEngine (it stays exactly at the set pose; while paused AirSim 1.8.1 ignores
simSetVehiclePose, lesson from maqac-vehcom), the city as boxes (city_boxes.py, physics off), an external chase camera
on a smoothed, rate-limited heading. Every set pose is read back; frames whose readback is off by > 0.5 m are flagged.
Each output frame shows the AirSim view next to the logged map, altitude, wind and tilt, labelled
"Replay of logged HIL data". Nothing here is used for any result.

  python3 -m hil.airsim.replay_city settings S.json --city london
  (start AirSim Blocks with S.json; no PX4)
  python3 -m hil.airsim.replay_city render  --log <city>/air.jsonl --mission NAME --city london --out OUT
  python3 -m hil.airsim.replay_city compose --log <city>/air.jsonl --mission NAME --city london --out OUT [--title T]
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np

FPS_SAMPLE, FPS_VIDEO = 5, 25            # 5 frames per mission second, 25 fps video = 5x real time
YAW_RATE = np.radians(8.0)               # max chase-camera turn rate per mission second
BACK, HIGH, PITCH = 12.0, 14.0, -0.85    # chase camera: m behind, m above, rad down (looks over the buildings)
W, H = 960, 540


def mission_steps(log, name):
    meta, steps, on = None, [], False
    for line in open(log):
        r = json.loads(line)
        if r["type"] == "meta":
            meta = r
        elif r["type"] == "step" and r.get("mission") == name:
            on = on or r["wind_on"]
            if on:
                steps.append(r)
    if not steps:
        raise SystemExit(f"no wind-on steps for mission {name} in {log}")
    up = [k for k, s in enumerate(steps) if s["p"][2] > 0.5]       # end 3 s after the last airborne step (landed)
    if up:
        t_end = steps[up[-1]]["wall"] + 3.0
        steps = [s for s in steps if s["wall"] <= t_end]
    t = np.array([s["wall"] for s in steps]) - steps[0]["wall"]
    return meta, t, steps


def series(steps, key):
    return np.array([s[key] for s in steps], float)


def to_ned(p, depot, zg):
    p = np.asarray(p, float)
    return np.stack([p[..., 1] - depot[1], p[..., 0] - depot[0], zg - p[..., 2]], -1)


def smooth_yaw(V, dt):
    """Heading of the horizontal velocity, held when slow, rate-limited and smoothed."""
    raw = np.arctan2(V[:, 0], V[:, 1])           # NED: atan2(east, north) from city (x east, y north)
    sp = np.hypot(V[:, 0], V[:, 1])
    y = np.zeros(len(raw))
    cur = raw[np.argmax(sp > 1.0)] if (sp > 1.0).any() else 0.0
    for k in range(len(raw)):
        if sp[k] > 1.0:
            d = (raw[k] - cur + np.pi) % (2 * np.pi) - np.pi
            cur += np.clip(d, -YAW_RATE * dt, YAW_RATE * dt)
        y[k] = cur
    w = max(1, int(1.0 / dt))
    return np.convolve(np.pad(y, (w, w), mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), "valid")


def resample(t, steps):
    T = np.arange(0, t[-1], 1.0 / FPS_SAMPLE)
    P = np.stack([np.interp(T, t, series(steps, "p")[:, i]) for i in range(3)], -1)
    V = np.stack([np.interp(T, t, series(steps, "v")[:, i]) for i in range(3)], -1)
    Wd = np.stack([np.interp(T, t, series(steps, "w")[:, i]) for i in range(3)], -1)
    tilt = np.interp(T, t, series(steps, "tilt"))
    return T, P, V, Wd, tilt


def cmd_settings(a):
    s = {"SettingsVersion": 1.2, "SimMode": "Multirotor", "ClockSpeed": 1.0, "ViewMode": "NoDisplay",
         "PhysicsEngineName": "ExternalPhysicsEngine", "ApiServerPort": 41451,
         "Vehicles": {"UAV0": {"VehicleType": "SimpleFlight", "X": 0, "Y": 0, "Z": 0, "Yaw": 0}},
         "ExternalCameras": {"chase": {"CaptureSettings": [{"ImageType": 0, "Width": W, "Height": H,
                                                            "FOV_Degrees": 60}], "X": 0, "Y": 0, "Z": -20,
                                       "Pitch": -20, "Roll": 0, "Yaw": 0}}}
    json.dump(s, open(a.out, "w"), indent=1)
    print("wrote", a.out)


def cmd_render(a):
    import airsim
    from phaseN import candidates as C
    from hil.airsim.city_boxes import boxes
    meta, t, steps = mission_steps(a.log, a.mission)
    depot, zg = np.array(meta["depot"], float), float(meta["z_ground_ned"])
    T, P, V, _, tilt = resample(t, steps)
    Q = to_ned(P, depot, zg)
    yaw = smooth_yaw(V, 1.0 / FPS_SAMPLE)
    c = airsim.MultirotorClient(timeout_value=60)
    c.confirmConnection()
    for n in [n for n in c.simListSceneObjects() if n.startswith(("TemplateCube", "Cylinder", "Cone", "OrangeBall"))]:
        c.simDestroyObject(n)
    assets = c.simListAssets()
    asset = next((x for x in ("1M_Cube", "Cube", "1M_Cube_Chamfer") if x in assets), None)
    if asset is None:
        raise SystemExit(f"no cube asset; some assets: {assets[:30]}")
    city, _ = C.setup(a.city)
    bx = boxes(city)
    od = os.path.join(a.out, "airsim")
    os.makedirs(od, exist_ok=True)
    marker = os.path.join(a.out, "boxes_done")
    if not os.path.exists(marker):
        for i, (x0, y0, x1, y1, h) in enumerate(bx):
            cn = to_ned([(x0 + x1) / 2, (y0 + y1) / 2, h / 2], depot, zg)
            c.simSpawnObject(f"pb_{i}", asset, airsim.Pose(airsim.Vector3r(*map(float, cn))),
                             airsim.Vector3r(float(y1 - y0), float(x1 - x0), float(h)), physics_enabled=False)
        sc = c.simGetObjectScale("pb_0")
        print(f"spawned {len(bx)} boxes with asset {asset}; box 0 scale readback {sc.x_val:.1f} {sc.y_val:.1f} {sc.z_val:.1f}",
              flush=True)
    badk, start = [], len([f for f in os.listdir(od) if f.endswith(".png")])
    for k in range(start, len(T)):
        n, e, d = map(float, Q[k])
        pitch = -np.radians(tilt[k]) if np.hypot(V[k, 0], V[k, 1]) > 1.0 else 0.0
        c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(n, e, d), airsim.to_quaternion(pitch, 0, float(yaw[k]))), True)
        cam = airsim.Pose(airsim.Vector3r(n - BACK * np.cos(yaw[k]), e - BACK * np.sin(yaw[k]), d - HIGH),
                          airsim.to_quaternion(PITCH, 0, float(yaw[k])))
        c.simSetCameraPose("chase", cam, external=True)
        for _ in range(5):                       # the set pose can land one tick later: wait for it before the grab
            rb = c.simGetVehiclePose().position
            err = float(np.linalg.norm([rb.x_val - n, rb.y_val - e, rb.z_val - d]))
            if err <= 0.5:
                break
            time.sleep(0.05)
        if err > 0.5:
            badk.append(k)
        r = c.simGetImages([airsim.ImageRequest("chase", airsim.ImageType.Scene, False, True)], external=True)[0]
        with open(os.path.join(od, f"{k:06d}.png"), "wb") as f:
            f.write(r.image_data_uint8)
        if k % 200 == 0:
            print(f"frame {k}/{len(T)} readback error {err:.2f} m", flush=True)
    json.dump(dict(frames=len(T), readback_over_0p5m=len(badk), bad_frames=badk, asset=asset, boxes=len(bx)),
              open(os.path.join(a.out, "render.json"), "w"))
    print("done", len(T), "frames; readback > 0.5 m:", len(badk), badk[:20])


def cmd_compose(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from phaseN import candidates as C
    from hil.airsim.city_boxes import boxes
    meta, t, steps = mission_steps(a.log, a.mission)
    T, P, V, Wd, tilt = resample(t, steps)
    city, _ = C.setup(a.city)
    bx = boxes(city)
    hmax = max(b[4] for b in bx)
    od, fd = os.path.join(a.out, "airsim"), os.path.join(a.out, "frames")
    os.makedirs(fd, exist_ok=True)
    ws = np.linalg.norm(Wd, axis=1)
    title = a.title or f"this paper HIL, {a.mission}: PX4 on Pixhawk 6C (HITL) in AirSim, PALM wind"
    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="#0f1420")
    ax_img = fig.add_axes([0.01, 0.30, 0.60, 0.62])
    ax_map = fig.add_axes([0.64, 0.38, 0.34, 0.54])
    ax_z = fig.add_axes([0.05, 0.07, 0.27, 0.17])
    ax_w = fig.add_axes([0.38, 0.07, 0.27, 0.17])
    ax_t = fig.add_axes([0.71, 0.07, 0.27, 0.17])
    for ax in (ax_map, ax_z, ax_w, ax_t):
        ax.set_facecolor("#151b2b")
        ax.tick_params(colors="#c9d1de")
        for s in ax.spines.values():
            s.set_color("#3a4459")
    for x0, y0, x1, y1, h in bx:
        ax_map.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=plt.cm.Greys(0.35 + 0.5 * h / hmax), lw=0))
    ax_map.plot(P[:, 0], P[:, 1], color="#5aa9ff", lw=1.0, alpha=0.5)
    dot, = ax_map.plot([], [], "o", color="#ffd166", ms=6)
    trail, = ax_map.plot([], [], color="#ffd166", lw=1.6)
    ax_map.set_aspect("equal")
    ax_map.set_xlim(0, city.size), ax_map.set_ylim(0, city.size)
    ax_map.set_title("Map and track (city model, m)", color="#e8ecf3")
    for ax, y, lab in ((ax_z, P[:, 2], "Altitude (m)"), (ax_w, ws, "Wind at the drone (m/s)"),
                       (ax_t, tilt, "Tilt (deg)")):
        ax.plot(T, y, color="#5aa9ff", lw=1.0)
        ax.set_title(lab, color="#e8ecf3")
        ax.set_xlabel("mission time (s)", color="#c9d1de")
    lines = [ax.axvline(0, color="#ffd166", lw=1.2) for ax in (ax_z, ax_w, ax_t)]
    ax_img.axis("off")
    im = ax_img.imshow(np.zeros((H, W, 3), np.uint8))
    fig.text(0.01, 0.955, title, color="#e8ecf3", fontsize=13, weight="bold")
    fig.text(0.01, 0.925, "REPLAY OF LOGGED HIL DATA (AirSim ground-truth poses); city boxes added for display only. 5x speed.",
             color="#ff9f6b", fontsize=10)
    clock = fig.text(0.50, 0.31, "", color="#e8ecf3", fontsize=10)
    n = len([f for f in os.listdir(od) if f.endswith(".png")])
    for k in range(n):
        im.set_data(plt.imread(os.path.join(od, f"{k:06d}.png"))[:, :, :3])
        dot.set_data([P[k, 0]], [P[k, 1]])
        trail.set_data(P[:k + 1, 0], P[:k + 1, 1])
        for ln in lines:
            ln.set_xdata([T[k], T[k]])
        clock.set_text(f"t = {T[k]:6.1f} s   alt {P[k, 2]:5.1f} m   wind {ws[k]:4.1f} m/s   tilt {tilt[k]:4.1f} deg")
        fig.savefig(os.path.join(fd, f"{k:06d}.png"), facecolor=fig.get_facecolor())
    mp4 = os.path.join(a.out, f"{a.mission}_replay.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS_VIDEO), "-i", os.path.join(fd, "%06d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", mp4], check=True)
    print("wrote", mp4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("settings")
    s.add_argument("out")
    s.add_argument("--city", required=True)
    for name in ("render", "compose"):
        r = sp.add_parser(name)
        r.add_argument("--log", required=True)
        r.add_argument("--mission", required=True)
        r.add_argument("--city", required=True)
        r.add_argument("--out", required=True)
        r.add_argument("--title")
    a = ap.parse_args()
    dict(settings=cmd_settings, render=cmd_render, compose=cmd_compose)[a.cmd](a)


if __name__ == "__main__":
    main()
