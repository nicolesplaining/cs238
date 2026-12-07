"""Frozen controllers and the safety shields (forecast-only and reserve with rationed release)."""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from .model import tariff


class IdlePolicy:
    def act(self, env, observation):
        return 0.0


class RulePolicy:
    def act(self, env, observation):
        if tariff(env.time_step+1) > 40:
            return -1.0 if env.soc > .15 else 0.0
        return 0.5 if env.soc < .75 else 0.0


class PPOPolicy:
    """A frozen PPO policy. Its elapsed-time feature keeps the training clock (96-step
    episodes) when it is run on shorter windows."""
    def __init__(self, path):
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        self.model = PPO.load(path, device="cpu")
        config_path = Path(path).parent/"config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        self.empirical_observation = config.get("disturbance_model") is not None
        self.training_horizon = int(config.get("horizon", 96))

    def act(self, env, observation):
        observation = policy_observation(env, observation, self.empirical_observation, self.training_horizon)
        action, _ = self.model.predict(observation, deterministic=True)
        return float(action[0])


def policy_observation(env, observation, empirical_training, training_horizon=None):
    """Keep the solar residual feature's units consistent across noise regimes.

    Synthetic-error policies were trained with solar error / forecast; empirical
    policies use error / installed capacity. The measured physical features are unchanged.
    Conversion sets this feature to zero when the PV forecast is zero.
    """
    empirical_environment = env.config.disturbance_model is not None
    if empirical_training == empirical_environment and training_horizon is None:
        return observation
    converted = np.array(observation, copy=True)
    if empirical_training != empirical_environment:
        forecast = float(env.generators[0, env.time_step])
        if forecast <= 0:
            converted[12] = 0.
        elif empirical_training:
            converted[12] *= forecast/30
        else:
            converted[12] *= 30/forecast
    if training_horizon is not None:
        if training_horizon <= 0: raise ValueError("Training horizon must be positive.")
        converted[16] = env.elapsed/training_horizon
    return converted


@dataclass
class ShieldDecision:
    action: float
    proposed: float
    intervened: bool
    forecast_safe: bool
    predictions: int


class ForecastShield:
    """Scale toward zero; return the least-violating candidate if none is safe.

    This is a heuristic, not a formal shielding guarantee. It cannot command
    extra discharge when the base controller chose zero, or protect against
    an unobserved future innovation. It never accesses an adversarial action.
    """

    scales = (1.0, .75, .5, .25, 0.0)

    def choose(self, env, proposed):
        proposed = float(np.clip(proposed, -1, 1))
        c = env.config
        best, best_gap, calls = proposed, np.inf, 0
        candidates = list(dict.fromkeys(proposed*s for s in self.scales))
        for action in candidates:
            v, converged = env.forecast_voltage(action)
            calls += 1
            gap = float(max(0, np.max(c.v_min+c.shield_margin-v), np.max(v-c.v_max+c.shield_margin))) if converged else np.inf
            if gap < best_gap:
                best, best_gap = action, gap
            if gap == 0:
                return ShieldDecision(action, proposed, abs(action-proposed)>1e-9, True, calls)
        return ShieldDecision(best, proposed, abs(best-proposed)>1e-9, False, calls)


class ReserveShield:
    """Shield-RK from NEXT_STEPS 1c: reserve plus rationed release.

    While the idle forecast is safe, the controller acts freely except that it may not
    discharge below `reserve` (fraction of capacity), and its action is scaled toward
    zero if the action itself is forecast unsafe. When even idling is forecast unsafe,
    the battery is load-bearing: the shield replaces the action with the smallest
    discharge (or charge, for overvoltage) whose forecast is safe, which may use the
    reserve. Rationing saves energy for a long surge instead of spending it at full power.
    ration=False keeps only the reserve (Shield-R, an ablation).
    Like ForecastShield it only uses the one-step forecast, never the next innovation.
    """

    levels = np.linspace(.05, 1, 20)

    def __init__(self, reserve=.2, ration=True):
        self.reserve, self.ration = reserve, ration

    def choose(self, env, proposed):
        proposed = float(np.clip(proposed, -1, 1))
        c, calls = env.config, 0

        def check(action):
            """(safe, too low) for the one-step voltage forecast under `action`."""
            nonlocal calls
            calls += 1
            v, ok = env.forecast_voltage(action)
            low = not ok or np.min(v) < c.v_min+c.shield_margin
            return ok and not low and np.max(v) <= c.v_max-c.shield_margin, low

        def decide(action, safe=True):
            return ShieldDecision(action, proposed, abs(action-proposed) > 1e-9, safe, calls)

        d = env.sim.devices[6]
        room = d.eff*max(env.soc-self.reserve, 0)/env.sim.delta_t*env.sim.baseMVA/c.battery_mw
        action = max(proposed, -min(1., room))          # keep the reserve
        idle_safe, low = check(0.)
        if idle_safe or not self.ration:
            for scaled in (action, action/2, 0.):           # scale an unsafe action toward zero
                if scaled == 0. or check(scaled)[0]:
                    return decide(scaled)
        direction = -1. if low else 1.                      # load-bearing: smallest safe correction
        for level in self.levels:
            if check(direction*level)[0]:
                return decide(direction*level)
        return decide(direction, False)


def make_shield(name):
    """False/None, True or 'forecast' (milestone shield), 'reserve<percent>' (Shield-RK)
    or 'reserveonly<percent>' (reserve without rationed release)."""
    if not name:
        return None
    if name is True or name == "forecast":
        return ForecastShield()
    if name.startswith("reserveonly"):
        return ReserveShield(int(name[len("reserveonly"):])/100, ration=False)
    if name.startswith("reserve"):
        return ReserveShield(int(name[len("reserve"):])/100)
    raise ValueError("Unknown shield.")
