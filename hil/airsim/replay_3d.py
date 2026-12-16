#!/usr/bin/env python3
"""Demo video of a logged HIL mission: zoomed-out 3-D view of the city model with a schematic X500 quadrotor.

Reads the flight log of the HIL run (air_wind.py log, AirSim ground-truth poses) and draws it with matplotlib; no
AirSim and no flight controller are needed. The drone is drawn enlarged with a drop line and a ground shadow, so it
stays visible from far away and rests on the ground after landing. Display only; nothing here is used for a result.

  python3 -m hil.airsim.replay_3d --log <city>/air.jsonl --mission NAME --city london --label "Re-timed" --out X.mp4
"""
import argparse
import subprocess

import numpy as np

from hil.airsim.replay_city import mission_steps, series

FPS, SPEED, LAND_SPEED = 25, 4.0, 1.0
NAMES = {"london": "London", "manhattan": "Manhattan", "procedural": "Procedural city"}


def box_faces(x0, y0, x1, y1, z0, z1):
    a, b, c, d = (x0, y0), (x1, y0), (x1, y1), (x0, y1)
    top = [(*p, z1) for p in (a, b, c, d)]
    sides = [[(*p, z0), (*q, z0), (*q, z1), (*p, z1)] for p, q in ((a, b), (b, c), (c, d), (d, a))]
    return [top] + sides


def x500(x, y, z, yaw, s, parcel):
    """Faces and colours of a schematic Holybro X500 (span s): carbon plates and arms in an X, four rotors,
    two landing skids and, on the way out, the parcel under the body. z is the height of the skids."""
    c, sn = np.cos(yaw), np.sin(yaw)

    def w(u, v, h):
        return (x + c * u - sn * v, y + sn * u + c * v, z + h)

    def slab(u0, v0, u1, v1, h0, h1):
        a, b, cc, d = (u0, v0), (u1, v0), (u1, v1), (u0, v1)
        f = [[w(*q, h1) for q in (a, b, cc, d)]]
        f += [[w(*q, h0), w(*r, h0), w(*r, h1), w(*q, h1)] for q, r in ((a, b), (b, cc), (cc, d), (d, a))]
        return f

    faces, cols = [], []
    leg, top = 0.20 * s, 0.27 * s
    for v in (-0.16 * s, 0.16 * s):                            # skids and their struts
        f = slab(-0.22 * s, v - 0.012 * s, 0.22 * s, v + 0.012 * s, 0.0, 0.025 * s)
        f += slab(-0.02 * s, v - 0.012 * s, 0.02 * s, v + 0.012 * s, 0.025 * s, leg)
        faces += f
        cols += ["#343a40"] * len(f)
    if parcel:
        f = slab(-0.09 * s, -0.09 * s, 0.09 * s, 0.09 * s, 0.03 * s, leg - 0.01 * s)
        faces += f
        cols += ["#e9c46a"] * len(f)
    r_arm = 0.36 * s
    for i, ang in enumerate(np.radians([45, 135, 225, 315])):  # arms, flat, in an X
        du, dv = np.cos(ang), np.sin(ang)
        nu, nv = -dv * 0.022 * s, du * 0.022 * s
        faces.append([w(nu, nv, top), w(r_arm * du + nu, r_arm * dv + nv, top),
                      w(r_arm * du - nu, r_arm * dv - nv, top), w(-nu, -nv, top)])
        cols.append("#212529")
    f = slab(-0.13 * s, -0.09 * s, 0.13 * s, 0.09 * s, leg, top + 0.02 * s)   # body plates
    faces += f
    cols += ["#212529"] + ["#495057"] * 4
    f = slab(0.10 * s, -0.03 * s, 0.15 * s, 0.03 * s, leg + 0.01 * s, top + 0.03 * s)   # nose marker (front)
    faces += f
    cols += ["#e63946"] * len(f)
    th = np.linspace(0, 2 * np.pi, 15)[:-1]
    for i, ang in enumerate(np.radians([45, 135, 225, 315])):  # rotors: front pair light, rear pair darker
        cu, cv = r_arm * np.cos(ang), r_arm * np.sin(ang)
        faces.append([w(cu + 0.19 * s * np.cos(q), cv + 0.19 * s * np.sin(q), top + 0.05 * s) for q in th])
        cols.append((0.75, 0.80, 0.86, 0.75) if i in (0, 3) else (0.45, 0.50, 0.56, 0.75))
    return faces, cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--mission", required=True)
    ap.add_argument("--city", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from phaseN import candidates as C
    from hil.airsim.city_boxes import boxes

    _, t, steps = mission_steps(a.log, a.mission)
    zlog = np.maximum(series(steps, "p")[:, 2], 0.0)
    up = np.where(zlog > 4.0)[0]
    t_land = t[up[-1]] - 2.0 if len(up) else t[-1]            # the final descent is shown slower
    T = np.concatenate([np.arange(0, t_land, SPEED / FPS), np.arange(t_land, t[-1], LAND_SPEED / FPS)])
    P = np.stack([np.interp(T, t, series(steps, "p")[:, i]) for i in range(3)], -1)
    P[:, 2] = np.maximum(P[:, 2], 0.0)                         # the drone never goes below the ground
    Wd = np.stack([np.interp(T, t, series(steps, "w")[:, i]) for i in range(3)], -1)
    ws = np.linalg.norm(Wd, axis=1)
    tilt = np.interp(T, t, series(steps, "tilt"))
    city, _ = C.setup(a.city)
    bx = boxes(city)

    # window: the track with a margin, square
    c = 0.5 * (P[:, :2].min(0) + P[:, :2].max(0))
    half = max(0.5 * np.ptp(P[:, :2], axis=0).max() + 45.0, 110.0)
    x0, x1, y0, y1 = c[0] - half, c[0] + half, c[1] - half, c[1] + half
    near = [b for b in bx if b[2] > x0 and b[0] < x1 and b[3] > y0 and b[1] < y1]
    near = [(max(b[0], x0), max(b[1], y0), min(b[2], x1), min(b[3], y1), b[4]) for b in near]
    ztop = max([b[4] for b in near] + [P[:, 2].max()]) + 8.0
    hmax = max(b[4] for b in bx)
    far = int(np.argmax(np.linalg.norm(P[:, :2] - P[0, :2], axis=1)))

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="white")
    ax = fig.add_axes([-0.10, -0.08, 0.84, 1.04], projection="3d", computed_zorder=False)
    ax_map = fig.add_axes([0.70, 0.50, 0.27, 0.40])
    ax_z = fig.add_axes([0.70, 0.34, 0.27, 0.09])
    ax_w = fig.add_axes([0.70, 0.20, 0.27, 0.09])
    ax_t = fig.add_axes([0.70, 0.06, 0.27, 0.09])

    # static 3-D scene
    gx0, gx1, gy0, gy1 = max(x0, 0.0), min(x1, city.size), max(y0, 0.0), min(y1, city.size)
    ax.set_xlim(x0, x1), ax.set_ylim(y0, y1), ax.set_zlim(0, ztop)
    ax.set_box_aspect((x1 - x0, y1 - y0, ztop), zoom=1.15)
    d = P[0, :2] - c                                           # camera on the depot's side, so the landing is in front
    ax.view_init(elev=36, azim=float(np.degrees(np.arctan2(d[1], d[0]))) + 18.0)
    ax.set_axis_off()
    ax.add_collection3d(Poly3DCollection([[(gx0, gy0, 0), (gx1, gy0, 0), (gx1, gy1, 0), (gx0, gy1, 0)]],
                                         facecolor="#e9ecef", edgecolor="#adb5bd", linewidth=0.8, zorder=0))
    faces, cols = [], []
    for b in near:
        f = box_faces(b[0], b[1], b[2], b[3], 0.0, b[4])
        g = 0.80 - 0.35 * b[4] / hmax
        faces += f
        cols += [(g, g, g + 0.03, 1.0)] * len(f)
    ax.add_collection3d(Poly3DCollection(faces, facecolors=cols, edgecolor=(0.35, 0.37, 0.42, 0.6), linewidth=0.25,
                                         shade=True, lightsource=LightSource(azdeg=300, altdeg=55), zorder=1))
    ax.plot(P[:, 0], P[:, 1], P[:, 2], color="#3a6ea5", lw=1.2, alpha=0.55, zorder=5)
    pad = 0.05 * (x1 - x0)                                     # landing pad at the depot
    ax.add_collection3d(Poly3DCollection([[(P[0, 0] - pad, P[0, 1] - pad, 0.2), (P[0, 0] + pad, P[0, 1] - pad, 0.2),
                                           (P[0, 0] + pad, P[0, 1] + pad, 0.2), (P[0, 0] - pad, P[0, 1] + pad, 0.2)]],
                                         facecolor=(0.16, 0.62, 0.56, 0.45), edgecolor="#2a9d8f", linewidth=1.5, zorder=4))
    for k, lab, col in ((0, "Depot", "#2a9d8f"), (far, "Customer", "#e76f51")):
        ax.plot([P[k, 0]], [P[k, 1]], [0.5], "o", color=col, ms=11, mec="black", mew=0.8, zorder=6)
        ax.text(P[k, 0], P[k, 1], ztop * 0.55, lab, color=col, fontsize=15, weight="bold", ha="center", zorder=30,
                bbox=dict(facecolor="white", edgecolor=col, boxstyle="round,pad=0.25", alpha=0.9))
        ax.plot([P[k, 0]] * 2, [P[k, 1]] * 2, [0.5, ztop * 0.52], color=col, lw=1.0, ls=":", zorder=6)

    # static map and series
    for b in bx:
        ax_map.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], color=plt.cm.Greys(0.3 + 0.5 * b[4] / hmax), lw=0))
    ax_map.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#3a6ea5", lw=1.2, ls="--"))
    ax_map.plot(P[:, 0], P[:, 1], color="#3a6ea5", lw=1.0, alpha=0.6)
    ax_map.set_aspect("equal"), ax_map.set_xlim(0, city.size), ax_map.set_ylim(0, city.size)
    ax_map.set_title("Whole city model, view from above (m)", fontsize=12)
    for axs, y, lab in ((ax_z, P[:, 2], "Height above ground (m)"), (ax_w, ws, "Wind at the drone (m/s)"),
                        (ax_t, tilt, "Tilt (deg)")):
        axs.plot(T, y, color="#3a6ea5", lw=1.2)
        axs.set_title(lab, fontsize=11, loc="left"), axs.set_xlim(0, T[-1]), axs.grid(alpha=0.3)
    ax_t.set_xlabel("flight time (s)")
    fig.text(0.02, 0.955, f"{NAMES.get(a.city, a.city)}: delivery route flown by PX4 on a Pixhawk 6C, hardware in the loop",
             fontsize=20, weight="bold")
    fig.text(0.02, 0.922, (a.label + ". " if a.label else "") + f"Replay of the logged flight, {SPEED:g}x speed (landing at real speed). "
             "X500 drawn enlarged (yellow box: parcel); dotted line: height above ground.",
             fontsize=12.5, color="#495057")

    # moving parts
    s = 0.095 * (x1 - x0)                                      # span of the drawn X500 (enlarged)
    Vh = np.stack([np.interp(T, t, series(steps, "v")[:, i]) for i in range(2)], -1)
    sp = np.linalg.norm(Vh, axis=1)
    yaw = np.zeros(len(P))
    fast = np.where(sp > 2.0)[0]                               # heading only from clear horizontal motion
    yaw[0] = np.arctan2(Vh[fast[0], 1], Vh[fast[0], 0]) if len(fast) else 0.0
    for k in range(1, len(P)):                                 # held when slow; one shortest turn, at most 40 deg/s
        tgt = np.arctan2(Vh[k, 1], Vh[k, 0]) if sp[k] > 2.0 else yaw[k - 1]
        d = (tgt - yaw[k - 1] + np.pi) % (2 * np.pi) - np.pi
        lim = np.radians(40.0) * (T[k] - T[k - 1])
        yaw[k] = yaw[k - 1] + np.clip(d, -lim, lim)
    drone = Poly3DCollection(box_faces(0, 0, 1, 1, 0, 1), facecolor="#212529", edgecolor="#f8f9fa", linewidth=0.7,
                             zorder=20, animated=True)
    ax.add_collection3d(drone)
    shadow = Poly3DCollection([[(0, 0, 0)] * 4], facecolor=(0, 0, 0, 0.35), edgecolor="none", zorder=8, animated=True)
    ax.add_collection3d(shadow)
    drop, = ax.plot([], [], [], color="black", lw=1.0, ls=":", zorder=9, animated=True)
    trail, = ax.plot([], [], [], color="#e76f51", lw=2.6, zorder=10, animated=True)
    dot, = ax_map.plot([], [], "X", color="#212529", mec="white", ms=10, animated=True)
    mtrail, = ax_map.plot([], [], color="#e76f51", lw=1.8, animated=True)
    cur = [axs.axvline(0, color="#e76f51", lw=1.4, animated=True) for axs in (ax_z, ax_w, ax_t)]
    clock = fig.text(0.02, 0.06, "", fontsize=15, family="DejaVu Sans Mono", animated=True,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    state = fig.text(0.02, 0.025, "", fontsize=15, weight="bold", animated=True,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    dyn = [shadow, drop, trail, drone, dot, mtrail, clock, state] + cur

    fig.canvas.draw()
    bg = fig.canvas.copy_from_bbox(fig.bbox)
    w, h = fig.canvas.get_width_height()
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           "-preset", "medium", "-an", a.out], stdin=subprocess.PIPE)
    flown = False
    n = len(T)
    for k in list(range(n)) + [n - 1] * int(3 * FPS):          # hold the last frame for 3 s
        x, y, z = P[k]
        flown = flown or z > 2.0
        fc, cl = x500(x, y, z, yaw[k], s, k <= far)
        drone.set_verts(fc), drone.set_facecolor(cl)
        shadow.set_verts([[(x - s / 2, y - s / 2, 0.3), (x + s / 2, y - s / 2, 0.3), (x + s / 2, y + s / 2, 0.3),
                           (x - s / 2, y + s / 2, 0.3)]])
        drop.set_data_3d([x, x], [y, y], [0, z])
        trail.set_data_3d(P[:k + 1, 0], P[:k + 1, 1], P[:k + 1, 2])
        dot.set_data([x], [y]), mtrail.set_data(P[:k + 1, 0], P[:k + 1, 1])
        for c_ in cur:
            c_.set_xdata([T[k], T[k]])
        clock.set_text(f"t = {T[k]:5.1f} s    height {z:4.1f} m    wind {ws[k]:4.1f} m/s    tilt {tilt[k]:4.1f} deg")
        if flown and z < 0.6:
            state.set_text("Landed at the depot"), state.set_color("#2a9d8f")
        elif flown and T[k] >= t_land:
            state.set_text("Landing at the depot"), state.set_color("#2a9d8f")
        elif abs(k - far) * SPEED / FPS < 2.5:
            state.set_text("At the customer"), state.set_color("#e76f51")
        elif not flown:
            state.set_text("Take-off"), state.set_color("#495057")
        else:
            state.set_text("Outbound, with the parcel" if k <= far else "Return, empty"), state.set_color("#495057")
        fig.canvas.restore_region(bg)
        drone.do_3d_projection(), shadow.do_3d_projection()
        for art in dyn:
            art.axes.draw_artist(art) if getattr(art, "axes", None) is not None else fig.draw_artist(art)
        ff.stdin.write(fig.canvas.buffer_rgba().tobytes())
    ff.stdin.close()
    ff.wait()
    print(a.out, "frames", n + 3 * FPS, "boxes", len(near))


if __name__ == "__main__":
    main()
