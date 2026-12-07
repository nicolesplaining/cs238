"""Replay held-out, unquantized measured errors through the toy feeder.

Historical error traces are transferred to ANM6's deterministic base forecasts.
These are not reconstructed measurements of the German grid or a real feeder.
"""

import numpy as np
from .env import BatteryEnv
from .policies import make_shield
from .search import action_for


def historical_days(cache, year=2019):
    with np.load(cache, allow_pickle=False) as arrays:
        values,valid,steps,years,dates,timestamps = [arrays[k] for k in ("values","valid","steps","years","dates","timestamps")]
    days,excluded = [],[]
    for date in sorted(set(dates[years==year])):
        indices = np.flatnonzero(dates==date)
        if (len(indices)!=96 or not np.all(valid[indices]) or
            not np.array_equal(steps[indices],np.arange(96)) or
            not np.all(np.diff(timestamps[indices])==15*60*1_000_000_000)):
            excluded.append(str(date))
            continue
        days.append({"date":str(date),"residuals":values[indices].copy()})
    if not days:
        raise ValueError("No complete held-out days found.")
    return days,excluded


def evaluate_history(config, policy, days, shielded=False):
    if config.disturbance_model is None or config.random_start:
        raise ValueError("Historical replay requires the empirical units and fixed initial conditions.")
    if config.start_step+config.horizon >= 96:
        raise ValueError("Replay window must fit within one measured day, including the initial state.")
    env=BatteryEnv(config)
    shield=make_shield(shielded)
    rows=[]
    for episode,day in enumerate(days):
        obs,initial=env.reset(seed=0,options={"initial_residual":day["residuals"][config.start_step],"allow_initial_failure":True})
        failed,invalid=initial["voltage_failure"],False
        cost=0.
        interventions=violation_steps=unsafe_forecasts=0
        vmin=min(initial["voltages"])
        for i in range(config.horizon):
            action,decision=action_for(env,policy,obs,shield)
            residual=day["residuals"][config.start_step+i+1]
            obs,_,terminated,truncated,info=env.step_residual([action],residual)
            failed |= info["voltage_failure"]
            invalid |= info["solver_failure"]
            cost += info["cost"]
            vmin=min(vmin,min(info["voltages"]))
            violation_steps += int(info["voltage_failure"])
            if decision:
                interventions += int(decision.intervened)
                unsafe_forecasts += int(not decision.forecast_safe)
            if terminated or truncated: break
        rows.append({"episode":episode,"date":day["date"],"steps":i+1,"initial_failure":int(initial["voltage_failure"]),
                     "voltage_failure":int(failed),"solver_failure":int(invalid),"cost":cost,"min_voltage":vmin,
                     "end_soc":env.soc,"violation_steps":violation_steps,"shield_interventions":interventions,
                     "unsafe_forecasts":unsafe_forecasts,"power_flow_calls":env.power_flow_calls})
    n=len(rows); failures=sum(r["voltage_failure"] for r in rows)
    return {"episodes":n,"failed_episodes":failures,"failure_rate":failures/n,
            "mean_cost":float(np.mean([r["cost"] for r in rows])),
            "solver_failures":sum(r["solver_failure"] for r in rows),"rows":rows,
            "interpretation":"Unquantized 2019 national forecast-error traces transferred to ANM6 forecasts. Days are consecutive and not statistically independent."}
