"""The released optimiser (wind-aware-delivery b2362ec, sim/trajopt.py) with the flight controller's envelope as a
constraint of the optimisation itself (arm B5-E).

The release penalises tilt, thrust, ground speed and height. This module adds, with the same squared-violation penalty
and the same continuation, the PX4 envelope of phaseN.trackable (horizontal speed, climb and descent rate, horizontal
and vertical acceleration), each at MARGIN x its limit, and requires it (at 1 x the limit) for a leg to be feasible.
Nothing else changes: same cost, same samples, same solver, same refusals.

The release's code is MIT-licensed; LegProblem.evaluate / cost_batch / _ok below follow it line by line, with the
envelope terms added. Module-level settings are read from the release's trajopt at call time, so the city configs
applied by run_experiments.apply_config still take effect.

    from phaseN import trajopt_env; trajopt_env.install()      # before mission.run_mission
"""
import numpy as np

from phaseN.trackable import LIMITS, MARGIN

_T = None          # the release's trajopt module


def envelope_violation(v, acc, lim=LIMITS, k=MARGIN):
    """Squared violation per sample (m/s and m/s^2 units) of k x each limit, and the worst ratio to 1 x the limit."""
    vh = np.hypot(v[:, 0], v[:, 1])
    ah = np.hypot(acc[:, 0], acc[:, 1])
    vz, az = v[:, 2], acc[:, 2]
    vz_lim = np.where(vz >= 0, lim["vz_up"], lim["vz_dn"])
    az_lim = np.where(az >= 0, lim["az_up"], lim["az_dn"])
    terms = (np.maximum(vh - k * lim["vh"], 0.0) ** 2 + np.maximum(np.abs(vz) - k * vz_lim, 0.0) ** 2
             + np.maximum(ah - k * lim["ah"], 0.0) ** 2 + np.maximum(np.abs(az) - k * az_lim, 0.0) ** 2)
    worst = max(float((vh / lim["vh"]).max()), float((np.abs(vz) / vz_lim).max()),
                float((ah / lim["ah"]).max()), float((np.abs(az) / az_lim).max()))
    return terms, worst


def install():
    """Replace trajopt.LegProblem by the envelope-constrained version (idempotent)."""
    global _T
    import trajopt as T
    _T = T
    if getattr(T.LegProblem, "_envelope", False):
        return
    T.LegProblem = _make(T.LegProblem)


def _make(Base):
    T = _T

    class EnvLegProblem(Base):
        _envelope = True

        def evaluate(self, x, n_int, details=False):
            q, Tp = self.unpack(x, n_int)
            try:
                C = T.spline_coeffs(q, Tp)
            except np.linalg.LinAlgError:
                return 1e12 if not details else None
            p, v, acc, jerk, dt = T.sample(C, Tp)
            U = self.wind.mean_many(p)
            TI = self.wind.ti_many(p)
            Pw, phi, phi_cc = T.tilt_power_cc(v, acc, U, TI, self.mass, self.P)
            E = float(np.sum(Pw * dt))
            J = T.W_JERK * float(np.sum(np.einsum("ni,ni->n", jerk, jerk) * dt))
            pc, _, _, _, dtc = T.sample(C, Tp, k=self.k_col)
            r = np.minimum(np.linalg.norm(pc - self.a, axis=1), np.linalg.norm(pc - self.b, axis=1))
            dreq = np.minimum(T.D_SAFE, 0.9 * np.min(self.d_end) + r * (T.D_SAFE / 15.0))
            clr = T.clearance_many(self.city, pc)
            v_c = np.maximum(dreq - clr, 0.0)
            v_t = np.maximum(phi_cc - T.PHI_LIM, 0.0)
            v_f = np.maximum(T.thrust_per_rotor(acc, v, U, self.mass, self.P) - T.THRUST_FRAC * self.P.T_max, 0.0)
            v_v = np.maximum(np.linalg.norm(v, axis=1) - T.V_MAX, 0.0)
            v_z = np.maximum(T.Z_MIN - p[:, 2], 0.0) + np.maximum(p[:, 2] - T.Z_MAX, 0.0)
            v_e, worst = envelope_violation(v, acc)
            pen = self.w_pen * float(np.sum(((v_t / 5.0) ** 2 + v_f ** 2 + v_v ** 2 + v_z ** 2 + v_e) * dt)
                                     + np.sum(v_c ** 2 * dtc))
            if details:
                return dict(E=E, q=q, T=Tp, C=C, max_tilt_cc=float(phi_cc.max()), max_tilt=float(phi.max()),
                            min_clear_margin=float((clr - dreq).min()), max_thrust_excess=float(v_f.max()),
                            max_speed=float(np.linalg.norm(v, axis=1).max()),
                            z_range=(float(p[:, 2].min()), float(p[:, 2].max())), envelope_worst=worst)
            return self.w_energy * (E + J) + pen

        def cost_batch(self, X, n_int):
            B = len(X)
            N = n_int + 1
            Q = np.concatenate([np.broadcast_to(self.a, (B, 1, 3)), X[:, :3 * n_int].reshape(B, n_int, 3),
                                np.broadcast_to(self.b, (B, 1, 3))], axis=1)
            Tp = np.exp(np.clip(X[:, 3 * n_int:], np.log(0.2), np.log(600.0)))
            M = np.zeros((B, 6 * N, 6 * N))
            rhs = np.zeros((B, 6 * N, 3))
            R0 = [T._row(0.0, d) for d in range(5)]
            R1 = [T._row(1.0, d) for d in range(5)]
            r = 0
            for d in (0, 1, 2):
                M[:, r, 0:6] = R0[d]
                if d == 0:
                    rhs[:, r] = Q[:, 0]
                r += 1
            for i in range(N - 1):
                M[:, r, 6 * i:6 * i + 6] = R1[0]
                rhs[:, r] = Q[:, i + 1]
                r += 1
                M[:, r, 6 * (i + 1):6 * (i + 1) + 6] = R0[0]
                rhs[:, r] = Q[:, i + 1]
                r += 1
                Tm = np.maximum(Tp[:, i], Tp[:, i + 1])
                for d in (1, 2, 3, 4):
                    M[:, r, 6 * i:6 * i + 6] = R1[d][None, :] * ((Tm / Tp[:, i]) ** d)[:, None]
                    M[:, r, 6 * (i + 1):6 * (i + 1) + 6] = -R0[d][None, :] * ((Tm / Tp[:, i + 1]) ** d)[:, None]
                    r += 1
            for d in (0, 1, 2):
                M[:, r, 6 * (N - 1):6 * N] = R1[d]
                if d == 0:
                    rhs[:, r] = Q[:, -1]
                r += 1
            try:
                C = np.linalg.solve(M, rhs).reshape(B, N, 6, 3)
            except np.linalg.LinAlgError:
                return np.array([self.evaluate(x, n_int) for x in X])
            k = T.K_SAMPLES
            ss = (np.arange(k) + 0.5) / k
            Bd = [np.array([T._row(x, d) for x in ss]) for d in range(4)]
            der = [np.einsum("kj,bnjc->bnkc", Bd[d], C) / Tp[:, :, None, None] ** d for d in range(4)]
            p, v, acc, jerk = (x.reshape(-1, 3) for x in der)
            dt = np.repeat(Tp / k, k, axis=1).reshape(-1)
            U = self.wind.mean_many(p)
            TI = self.wind.ti_many(p)
            Pw, phi, phi_cc = T.tilt_power_cc(v, acc, U, TI, self.mass, self.P)
            sc = (np.arange(self.k_col) + 0.5) / self.k_col
            Bc = np.array([T._row(x, 0) for x in sc])
            pc = np.einsum("kj,bnjc->bnkc", Bc, C).reshape(-1, 3)
            dtc = np.repeat(Tp / self.k_col, self.k_col, axis=1).reshape(-1)
            rr = np.minimum(np.linalg.norm(pc - self.a, axis=1), np.linalg.norm(pc - self.b, axis=1))
            dreq = np.minimum(T.D_SAFE, 0.9 * np.min(self.d_end) + rr * (T.D_SAFE / 15.0))
            clr = T.clearance_many(self.city, pc)
            v_c = np.maximum(dreq - clr, 0.0)
            v_t = np.maximum(phi_cc - T.PHI_LIM, 0.0)
            v_f = np.maximum(T.thrust_per_rotor(acc, v, U, self.mass, self.P) - T.THRUST_FRAC * self.P.T_max, 0.0)
            v_v = np.maximum(np.linalg.norm(v, axis=1) - T.V_MAX, 0.0)
            v_z = np.maximum(T.Z_MIN - p[:, 2], 0.0) + np.maximum(p[:, 2] - T.Z_MAX, 0.0)
            v_e, _ = envelope_violation(v, acc)
            per = (self.w_energy * (Pw + T.W_JERK * np.einsum("ni,ni->n", jerk, jerk))
                   + self.w_pen * ((v_t / 5.0) ** 2 + v_f ** 2 + v_v ** 2 + v_z ** 2 + v_e)) * dt
            col = self.w_pen * v_c ** 2 * dtc
            return per.reshape(B, -1).sum(axis=1) + col.reshape(B, -1).sum(axis=1)

        @staticmethod
        def _ok(d):
            return bool(Base._ok(d) and d.get("envelope_worst", np.inf) <= 1.0 + 1e-3)

    return EnvLegProblem
