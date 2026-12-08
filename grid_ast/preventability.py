"""Tier 1b: why the reserve shield works, checked on the failures MCTS found.

scripts/final.py already shows that Shield-RK prevents the found failures and makes
search fail. This module adds what those runs do not show:
  * whether each failure is power-limited or energy-limited (per-step diagnostics),
  * hindsight bounds on how little energy prevention needs (O1, O2),
  * the shield under a surge that never ends, not just a nominal continuation,
  * and controllers to compare reserve size and the 5 mV margin.

Hindsight controllers know the disturbance sequence and only bound what is
physically possible. Every look-ahead runs on a deep copy of the simulator, so it
never changes the real battery state or consumes randomness. Voltages are minima
over buses 1-5, the buses the failure check uses.
"""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .env import BatteryEnv

DISCHARGE_GRID = tuple(-round(0.05*i, 2) for i in range(21))  # 0, -0.05, ..., -1.0


def load_sequences(search_path="results/final/search.jsonl", regime="synthetic"):
    """Most likely unshielded window failure per PPO policy: {name: (sequence, log_p)}.

    Same selection as scripts/final.py replay_all: best over its search seeds and methods.
    """
    best = {}
    for line in open(search_path):
        r = json.loads(line)
        if (r["experiment"] == "window" and r["regime"] == regime and r["shield"] is None
                and r["controller"] not in ("idle", "rule") and r["best_sequence"]):
            k = r["controller"]
            if k not in best or r["best_log_probability"] > best[k][1]:
                best[k] = (list(r["best_sequence"]), r["best_log_probability"])
    return dict(sorted(best.items()))


def extend(sequence, horizon, mode, nominal):
    """Extend a failure prefix to the full window.

    surge: repeat the last disturbance (the surge never ends).
    calm: use the nominal (no-kick) disturbance after the prefix, as in final.py's replays.
    """
    if mode not in ("surge", "calm"):
        raise ValueError("mode must be 'surge' or 'calm'.")
    prefix = [int(a) for a in sequence][:horizon]
    fill = prefix[-1] if mode == "surge" else int(nominal)
    return prefix + [fill]*(horizon - len(prefix))


def vmin_after(env, residual, action, full_soc=False):
    """Minimum bus 1-5 voltage after one step with this residual and action, on a copy.

    full_soc=True fills the copied battery first, to ask whether full power
    would have been enough if energy were not the constraint.
    Returns -inf when the power flow does not converge.
    """
    sim = deepcopy(env.sim)
    if full_soc:
        sim.devices[6].soc = sim.devices[6].soc_max
    _, _, _, _, ok = env._transition(sim, (env.time_step+1) % 96, np.asarray(residual, dtype=float),
                                     float(action)*env.config.battery_mw)
    v = np.array([sim.state["bus_v_magn"]["pu"][i] for i in range(1, 6)])
    return float(v.min()) if ok and np.all(np.isfinite(v)) else -np.inf


def minimal_safe_discharge(env, target, residual):
    """Smallest discharge on DISCHARGE_GRID whose next-step min voltage is >= target.

    Returns (action, safe). If no level is safe, returns full discharge (-1.0, False).
    """
    for action in DISCHARGE_GRID:
        if vmin_after(env, residual, action) >= target:
            return action, True
    return -1.0, False


class ConstantSchedule:
    """O1 (hindsight): idle for the first k steps, then discharge at a constant P MW."""
    def __init__(self, power_mw, start, battery_mw=20.0):
        self.action = -power_mw/battery_mw
        self.start = start

    def act(self, env, observation):
        return self.action if env.elapsed >= self.start else 0.0


class Clairvoyant:
    """O2 (hindsight): smallest discharge that keeps the actual next-step voltage >= target."""
    def __init__(self, sequence, target):
        self.sequence, self.target = [int(a) for a in sequence], target

    def act(self, env, observation):
        residual = env.noise.evolve(env.residual, self.sequence[env.elapsed])
        return minimal_safe_discharge(env, self.target, residual)[0]


class Shielded:
    """A base controller filtered by a shield from grid_ast.policies (e.g. make_shield('reserve0'))."""
    def __init__(self, base, shield):
        self.base, self.shield = base, shield

    def act(self, env, observation):
        return self.shield.choose(env, self.base.act(env, observation)).action


def run_one(config, controller, sequence, diagnostics=True):
    """Replay a fixed disturbance sequence; stop at the first failure.

    With diagnostics, each step also records two hindsight voltages under the
    true next disturbance: idle, and full discharge with a full battery.
    """
    env = BatteryEnv(config)
    observation, _ = env.reset(seed=0)
    rows, failure_step, mode = [], None, None
    for i, a in enumerate(sequence):
        row = {"step": i+1, "disturbance": int(a), "soc_before": env.soc}
        if diagnostics:
            true_residual = env.noise.evolve(env.residual, int(a))
            row["v_idle_next"] = vmin_after(env, true_residual, 0.0)
            row["v_full_next"] = vmin_after(env, true_residual, -1.0, full_soc=True)
        action = float(np.clip(controller.act(env, observation), -1, 1))
        observation, _, terminated, truncated, info = env.step_disturbance([action], int(a))
        row.update({"action": action, "charge_mw": info["actual_charge_mw"], "soc": info["soc"],
                    "min_v": min(info["voltages"][1:]), "load_error": info["residual"][0],
                    "solar_error": info["residual"][1], "cost": info["cost"]})
        rows.append(row)
        if info["voltage_failure"] or info["solver_failure"]:
            failure_step, mode = i+1, info["failure_mode"] or "solver_failure"
            break
        if terminated or truncated:
            break
    discharged = sum(max(0.0, -r["charge_mw"])*env.sim.delta_t for r in rows)
    summary = {"survived": failure_step is None and len(rows) == len(sequence),
               "failure_step": failure_step, "failure_mode": mode,
               "steps": len(rows), "min_v": min(r["min_v"] for r in rows),
               "end_soc": rows[-1]["soc"], "mwh_discharged": discharged,
               "cost": sum(r["cost"] for r in rows)}
    if diagnostics:
        summary["idle_unsafe_steps"] = sum(r["v_idle_next"] < config.v_min for r in rows)
        summary["power_limited_steps"] = sum(r["v_full_next"] < config.v_min for r in rows)
        last = rows[-1]
        summary["energy_limited_failure"] = bool(failure_step is not None
                                                 and last["v_full_next"] >= config.v_min
                                                 and last["soc_before"] < .06)
    return summary, rows
