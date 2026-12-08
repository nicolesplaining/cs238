import json

import numpy as np
import pytest

from grid_ast.env import BatteryEnv
from grid_ast.model import Config
from grid_ast.policies import IdlePolicy, RulePolicy, make_shield
from grid_ast.preventability import (Clairvoyant, ConstantSchedule, Shielded, extend, load_sequences,
                                     minimal_safe_discharge, run_one, vmin_after)

CONFIG = Config(start_step=24, horizon=32)


def test_extend_keeps_prefix_and_fills_window():
    seq = [5, 7, 7]
    assert extend(seq, 6, "surge", 4) == [5, 7, 7, 7, 7, 7]
    assert extend(seq, 6, "calm", 4) == [5, 7, 7, 4, 4, 4]
    assert extend(seq, 2, "calm", 4) == [5, 7]
    with pytest.raises(ValueError):
        extend(seq, 6, "other", 4)


def test_load_sequences_picks_most_likely_unshielded_window_failure(tmp_path):
    rows = [dict(experiment="window", regime="synthetic", shield=None, controller="synthetic_7",
                 best_sequence=[7, 7], best_log_probability=-50.0),
            dict(experiment="window", regime="synthetic", shield=None, controller="synthetic_7",
                 best_sequence=[6, 7], best_log_probability=-40.0),
            dict(experiment="shield", regime="synthetic", shield="reserve20", controller="synthetic_7",
                 best_sequence=[4], best_log_probability=-1.0),
            dict(experiment="window", regime="synthetic", shield=None, controller="idle",
                 best_sequence=[4], best_log_probability=-1.0),
            dict(experiment="window", regime="synthetic", shield=None, controller="synthetic_17",
                 best_sequence=None, best_log_probability=None)]
    path = tmp_path/"search.jsonl"
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    assert load_sequences(path) == {"synthetic_7": ([6, 7], -40.0)}


def test_lookahead_does_not_mutate_state():
    env = BatteryEnv(CONFIG)
    env.reset(seed=0)
    before = (env.soc, env.voltages.copy(), env.residual.copy(), env.time_step)
    vmin_after(env, env.noise.evolve(env.residual, 7), -1.0, full_soc=True)
    minimal_safe_discharge(env, 1.2, env.residual)
    assert env.soc == before[0] and env.time_step == before[3]
    np.testing.assert_array_equal(env.voltages, before[1])
    np.testing.assert_array_equal(env.residual, before[2])


def test_minimal_safe_discharge_is_zero_when_idle_is_safe():
    env = BatteryEnv(CONFIG)
    env.reset(seed=0)
    assert minimal_safe_discharge(env, .95, env.noise.forecast(env.residual, 25)) == (0.0, True)
    action, safe = minimal_safe_discharge(env, 1.2, env.residual)
    assert action == -1.0 and not safe


def test_constant_schedule_waits_then_discharges():
    _, rows = run_one(CONFIG, ConstantSchedule(4, 3), [4]*6, diagnostics=False)
    assert [r["action"] for r in rows] == [0, 0, 0, -.2, -.2, -.2]


def test_clairvoyant_takes_no_action_without_disturbance():
    seq = [4]*32
    summary, rows = run_one(CONFIG, Clairvoyant(seq, .95), seq, diagnostics=False)
    assert summary["survived"] and all(r["action"] == 0 for r in rows)


def test_shielded_reserve_only_never_breaks_reserve():
    _, rows = run_one(CONFIG, Shielded(RulePolicy(), make_shield("reserveonly40")), [7]*32, diagnostics=False)
    assert min(r["soc"] for r in rows) >= .40 - 1e-9


def test_run_one_reports_failure_and_diagnostics():
    summary, rows = run_one(CONFIG, IdlePolicy(), [7]*32)
    assert not summary["survived"] and summary["failure_mode"] == "bus_5_low"
    assert rows[-1]["min_v"] < .95 and rows[-1]["v_idle_next"] == pytest.approx(rows[-1]["min_v"])
