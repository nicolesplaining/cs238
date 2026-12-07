import numpy as np
from copy import deepcopy
from dataclasses import replace
from gym_anm.simulator import solve_load_flow

from grid_ast.env import BatteryEnv
from grid_ast.model import Config
from grid_ast.physics import dense_load_flow
from grid_ast.policies import ReserveShield, make_shield


def test_dense_load_flow_matches_gym_anm():
    env = BatteryEnv()
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        for bus in env.sim.buses.values():
            if not bus.is_slack:
                bus.p, bus.q = rng.normal(0, .3), rng.normal(0, .06)
        a, b = deepcopy(env.sim), deepcopy(env.sim)
        va, sa = solve_load_flow.solve_pfe_newton_raphson(a, xtol=1e-5)
        vb, sb = dense_load_flow(b, xtol=1e-5)
        assert sa == sb
        if sa:
            assert np.abs(va-vb).max() < 1e-10


def morning_env(soc):
    env = BatteryEnv(replace(Config(), start_step=24, horizon=32, initial_soc=soc))
    env.reset(seed=0)
    return env


def test_shield_lookahead_leaves_simulator_unchanged():
    env = morning_env(.5)
    before = (env.soc, env.voltages.copy())
    ReserveShield(.2).choose(env, -1.)
    assert env.soc == before[0] and np.array_equal(env.voltages, before[1])


def test_shield_action_in_range_and_keeps_reserve_when_safe():
    for soc in (.1, .2, .25, .6):
        env = morning_env(soc)
        d = ReserveShield(.2).choose(env, -1.)
        assert -1 <= d.action <= 1
        if d.forecast_safe and soc <= .2:
            # Below the reserve the battery may only discharge to restore a predicted violation.
            idle_safe = np.min(env.forecast_voltage(0.)[0]) >= env.config.v_min+env.config.shield_margin
            assert d.action >= 0 or not idle_safe


def test_reserve_only_never_discharges_below_reserve():
    env = morning_env(.15)
    assert make_shield("reserveonly20").choose(env, -1.).action >= 0
