"""Final experiments: the milestone protocol plus the status-update/TA next steps.

Usage: python scripts/final.py <train|cost|search|replay|all> [--small]

Changes from the milestone:
  * PPO reward credits stored energy at the off-peak price ($40/MWh), so emptying the
    battery is not free; trained 4x longer (262,144 steps).
  * Shield-RK (NEXT_STEPS 1c): reserve 10/20/30% plus rationed release, and a
    reserve-only ablation (Shield-R, 20%).
  * MC and MCTS against shielded controllers at 30k steps, 5 search seeds (1d, 1e);
    6k results are read off the same runs (searches are anytime).
  * 24-hour episodes at 15/50/75% initial charge (status update).
  * MCTS without persistent rollouts (Tier 2 sensitivity).
  * Replays of every found failure with each shield, continued to the window's end (TA).
--small runs one policy per regime and two search seeds, to check the pipeline first.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from grid_ast.model import Config
from grid_ast.policies import PPOPolicy, IdlePolicy, RulePolicy
from grid_ast.evaluate import evaluate
from grid_ast.historical import historical_days, evaluate_history
from grid_ast.search import search, replay

SMALL = "--small" in sys.argv
ROOT = Path("results/final_small" if SMALL else "results/final")
SEEDS = [7] if SMALL else [7, 17, 27, 37, 47]
SEARCH_SEEDS = [8100, 8101] if SMALL else [8100, 8101, 8102, 8103, 8104]
TRAIN_STEPS = 262_144
BUDGET = 30_000
OFF_PEAK = 40.0
BASE = replace(Config.load("configs/empirical_opsd.json"), stored_energy_price=OFF_PEAK)
WINDOW = dict(start_step=24, horizon=32, initial_soc=.5, random_start=False)   # 06:00-14:00, as in the milestone
DAILY = dict(start_step=0, horizon=96, random_start=False)


def config(regime, **kw):
    c = replace(BASE, **kw)
    return replace(c, disturbance_model=None) if regime == "synthetic" else c


def policy(name):
    """'idle', 'rule' or '<regime>_<seed>' (a trained PPO policy)."""
    if name in ("idle", "rule"):
        return IdlePolicy() if name == "idle" else RulePolicy()
    regime, seed = name.split("_")
    return PPOPolicy(ROOT/"training"/regime/f"seed{seed}"/"ppo.zip")


def ppo_names():
    return [f"{r}_{s}" for r in ("synthetic", "empirical") for s in SEEDS]


def regime_of(name):
    return name.split("_")[0]


# ----- training ------------------------------------------------------------------------------
def train_one(name):
    from grid_ast.train import train
    regime, seed = name.split("_")
    out = ROOT/"training"/regime/f"seed{seed}"
    if not (out/"ppo.zip").exists():
        train(config(regime), out, TRAIN_STEPS, int(seed))
    return name


# ----- cost and failure rate on held-out days and sampled days ------------------------------
def cost_one(job):
    name, shield = job
    days, _ = historical_days("data/opsd_residuals.npz")
    days = days[:60] if SMALL else days
    h = evaluate_history(config("empirical", **WINDOW), policy(name), days, shield or False)
    regimes = ("synthetic", "empirical") if name in ("idle", "rule") else (regime_of(name),)
    sampled = {r: evaluate(config(r, **WINDOW), policy(name), 200, 70000, shield or False) for r in regimes}
    rows = h["rows"]
    return {"controller": name, "shield": shield, "days": len(rows),
            "cost": sum(r["cost"] for r in rows)/len(rows),
            # Net of the change in stored energy, valued at the off-peak price.
            "net_cost": sum(r["cost"]-OFF_PEAK*100*(r["end_soc"]-.5) for r in rows)/len(rows),
            "end_soc": sum(r["end_soc"] for r in rows)/len(rows), "failed_days": h["failed_episodes"],
            "interventions": sum(r["shield_interventions"] for r in rows)/sum(r["steps"] for r in rows),
            "sampled": {r: {"failure_rate": s["failure_rate"], "wilson95": s["failure_rate_wilson95"],
                            "mean_cost": s["mean_cost"]} for r, s in sampled.items()}}


def cost_jobs():
    shields = [None, "reserve10", "reserve20", "reserve30"]
    return [("idle", None), ("rule", None)] + [(p, s) for p in ppo_names() for s in shields]


# ----- searches ------------------------------------------------------------------------------
def search_one(job):
    c = config(job["regime"], **(WINDOW if job["window"] else dict(DAILY, initial_soc=job["soc"])))
    r = search(c, policy(job["controller"]), job["method"], BUDGET, job["seed"], job["shield"] or False,
               persistent_rollout_probability=job["persist"])
    best = r["best"]
    return {**job, "rollouts": r["rollouts"], "failed_rollouts": r["failed_rollouts"],
            "power_flows": r["total_power_flows"],
            "failure_modes": r["failure_modes"], "history": [(h["transitions"], h["failures"], h["best_log_probability"])
                                                             for h in r["history"]],
            "best_log_probability": None if best is None else best["log_probability"],
            "best_sequence": None if best is None else best["sequence"],
            "best_found_at": None if best is None else best["found_at_transition"]}


def search_jobs():
    jobs = []

    def add(controller, regime, methods, shield=None, persist=.25, window=True, soc=.5, experiment="window"):
        for m in methods:
            for s in SEARCH_SEEDS:
                jobs.append(dict(experiment=experiment, controller=controller, regime=regime, method=m, seed=s,
                                 shield=shield, persist=persist, window=window, soc=soc))

    for b in ("idle", "rule"):
        for regime in ("synthetic", "empirical"):
            add(b, regime, ("mc", "mcts"))
    for p in ppo_names():
        r = regime_of(p)
        add(p, r, ("mc", "mcts"))                                              # milestone comparison, 30k
        add(p, r, ("mc", "mcts"), shield="reserve20", experiment="shield")    # 1d / 1e
        for shield in ("reserve10", "reserve30", "reserveonly20"):
            add(p, r, ("mcts",), shield=shield, experiment="shield")
        add(p, r, ("mcts",), persist=0., experiment="no_persistence")         # Tier 2 sensitivity
        for soc in (.15, .5, .75):                                             # status update: 24 h
            add(p, r, ("mc", "mcts"), window=False, soc=soc, experiment="daily")
    return jobs


# ----- replays of found failures with each shield (TA) ----------------------------------------
def replay_all():
    rows = [json.loads(line) for line in open(ROOT/"search.jsonl")]
    best = {}
    for r in rows:
        if r["experiment"] == "window" and r["controller"] not in ("idle", "rule") and r["best_sequence"]:
            k = r["controller"]
            if k not in best or r["best_log_probability"] > best[k]["best_log_probability"]:
                best[k] = r
    out = []
    for name, r in sorted(best.items()):
        c = config(r["regime"], **WINDOW)
        for controller, shield in ((name, None), (name, "forecast"), (name, "reserve10"), (name, "reserve20"),
                                   (name, "reserve30"), (name, "reserveonly20"), ("idle", None), ("rule", None)):
            for cont in (False, True):
                trace = replay(c, policy(controller), r["best_sequence"], shield or False, continue_nominal=cont)
                fail = next((t["elapsed"] for t in trace if t["voltage_failure"]), None)
                out.append({"failure_of": name, "log_probability": r["best_log_probability"], "controller": controller,
                            "shield": shield, "continued": cont, "failure_step": fail, "end_soc": trace[-1]["soc"]})
    (ROOT/"replay.json").write_text(json.dumps(out, indent=1))
    return out


def run_parallel(fn, jobs, path=None):
    with ProcessPoolExecutor(8) as ex, (open(path, "w") if path else open("/dev/null", "w")) as f:
        results = []
        for i, r in enumerate(ex.map(fn, jobs)):
            results.append(r)
            if path:
                f.write(json.dumps(r) + "\n")
                f.flush()
            print(i + 1, "/", len(jobs), flush=True)
    return results


if __name__ == "__main__":
    step = sys.argv[1]
    ROOT.mkdir(parents=True, exist_ok=True)
    if step in ("train", "all"):
        run_parallel(train_one, ppo_names())
    if step in ("cost", "all"):
        run_parallel(cost_one, cost_jobs(), ROOT/"cost.jsonl")
    if step in ("search", "all"):
        run_parallel(search_one, search_jobs(), ROOT/"search.jsonl")
    if step in ("replay", "all"):
        replay_all()
    print("done")
