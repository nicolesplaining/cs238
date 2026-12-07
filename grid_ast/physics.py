"""Gym-ANM AC power flow with one battery and fixed zero reactive setpoints.

Source network and Newton-Raphson solver: Henry and Ernst, Gym-ANM, 2021,
https://github.com/robinhenry/gym-anm (pinned release 2.0.1).

The restricted backend skips general-purpose QP projection because Q=0 and
the allowed P interval has an exact scalar projection. The original Simulator
remains available as a reference backend and is checked in regression tests.
No linear or DC approximation is used for the power flow.
"""

import numpy as np
from gym_anm.simulator.simulator import Simulator


def dense_load_flow(sim, xtol=1e-5, lim_iter=100):
    """gym-anm's solve_pfe_newton_raphson with dense instead of sparse matrices.

    Same equations, flat start, tolerance, iteration limit and simulator updates; on a
    6-bus network building scipy sparse matrices every iteration dominated run time.
    tests/test_core.py checks it against gym-anm's solver.
    """
    if not hasattr(sim, "_Y_dense"):
        sim._Y_dense = sim.Y_bus.toarray()
    Y, n = sim._Y_dense, sim.N_bus - 1
    s = np.array([complex(b.p, b.q) for i, b in sorted(sim.buses.items()) if not b.is_slack])

    def voltages(x):
        return np.concatenate(([1+0j], x[n:]*np.exp(1j*x[:n])))

    def mismatch(x):
        v = voltages(x)
        m = (v*np.conj(Y @ v))[1:] - s
        return np.concatenate((m.real, m.imag))

    x = np.array([0.]*n + [1.]*n)
    F = mismatch(x)
    diff, it = np.linalg.norm(F, np.inf), 0
    while diff > xtol and it < lim_iter:
        it += 1
        v = voltages(x)
        vn, i = v/abs(v), Y @ v
        dva = 1j*v[:, None]*np.conj(np.diag(i) - Y*v[None, :])
        dvm = np.diag(vn*np.conj(i)) + v[:, None]*np.conj(Y*vn[None, :])
        J = np.block([[dva[1:, 1:].real, dvm[1:, 1:].real], [dva[1:, 1:].imag, dvm[1:, 1:].imag]])
        try:
            x = x - np.linalg.solve(J, F)
        except np.linalg.LinAlgError:          # spsolve returns NaN for a singular Jacobian
            x = np.full_like(x, np.nan)
        F = mismatch(x)
        diff = np.linalg.norm(F, np.inf)
    stable = (not np.isnan(diff)) and diff <= xtol
    V = voltages(x)
    I = Y @ V
    for k, bus in enumerate(sim.buses.values()):
        bus.v, bus.i = V[k], I[k]
        if bus.is_slack:
            p = V[0]*np.conj(I[0])
            bus.p = p.real if not np.isnan(p.real) else np.inf
            bus.q = p.imag if not np.isnan(p.imag) else np.inf
    for dev in sim.devices.values():
        if dev.is_slack:
            dev.p, dev.q = sim.buses[dev.bus_id].p, sim.buses[dev.bus_id].q
    for branch in sim.branches.values():
        v_f, v_t = sim.buses[branch.f_bus].v, sim.buses[branch.t_bus].v
        branch.compute_currents(v_f, v_t)
        branch.compute_power_flows(v_f, v_t)
    return V, stable


class RestrictedSimulator(Simulator):
    def transition(self, P_load, P_potential, P_set_points, Q_set_points):
        if any(abs(q) > 1e-12 for q in Q_set_points.values()):
            raise ValueError("Restricted backend requires Q=0 for controllable devices.")
        for i in (1, 3, 5):
            self.devices[i].map_pq(P_load[i] / self.baseMVA)
        for i in (2, 4):
            d = self.devices[i]
            d.p_pot = float(np.clip(P_potential[i]/self.baseMVA, d.p_min, d.p_max))
            d.p = float(np.clip(P_set_points[i]/self.baseMVA, d.p_min, d.p_pot))
            d.q = 0.0
        d = self.devices[6]
        lo = max(d.p_min, (d.soc-d.soc_max)/(self.delta_t*d.eff))
        hi = min(d.p_max, d.eff*(d.soc-d.soc_min)/self.delta_t)
        d.p = float(np.clip(P_set_points[6]/self.baseMVA, lo, hi))
        d.q = 0.0
        d.update_soc(self.delta_t)
        self.devices[0].p = self.devices[0].q = 0.0
        self._get_bus_total_injections()
        _, self.pfe_converged = dense_load_flow(self, xtol=1e-5)
        self.state = self._gather_state()
        reward, loss, penalty = self._compute_reward()
        return self.state, reward, loss, penalty, self.pfe_converged
