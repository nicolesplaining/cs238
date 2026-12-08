"""Tier 1b runner: why the reserve shield works, on the final synthetic-trained policies.

Adds to scripts/final.py (results/final), without repeating it:
  1. energy- vs power-limited diagnostics for each found failure,
  2. reserve size: reserve-only and Shield-RK at 0/10/20/30%,
  3. the 5 mV margin: Shield-RK at margin 0 vs 0.005,
  4. hindsight bounds O1 (constant schedules) and O2 (minimal discharge),
  5. every replay under a never-ending surge as well as the nominal continuation,
  6. MCTS at 30k against Shield-RK with no reserve (reserve0), and its cost on the 2019
     days and sampled windows (final.py's cost_one), neither of which final.py ran.

Run from the repository root after scripts/final.py:  python -m scripts.preventability
Writes summary.csv, o1_grid.csv, traces/*.json, search_reserve0.jsonl, cost_reserve0.jsonl
and figures to --out.
"""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

from grid_ast.env import BatteryEnv
from grid_ast.policies import IdlePolicy, make_shield
from grid_ast.preventability import (Clairvoyant, ConstantSchedule, Shielded, extend, load_sequences,
                                     run_one)
from scripts.final import SEARCH_SEEDS, WINDOW, config, cost_one, policy, ppo_names, run_parallel, search_one
from scripts.final_tables import at_budget

O1_POWERS = tuple(range(0, 21, 2))
O1_STARTS = tuple(range(0, 11))
MARGIN = 0.005  # final.py's shield margin


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def controllers(name, sequence):
    """(label, shield margin, controller). Margin None = the controller does not use one."""
    ppo = policy(name)
    rows = [("PPO", None, ppo), ("Idle", None, IdlePolicy()), ("O2 hindsight", None, Clairvoyant(sequence, .95))]
    rows += [(f"Reserve-only {r}%", MARGIN, Shielded(ppo, make_shield(f"reserveonly{r}"))) for r in (10, 20, 30)]
    rows += [(f"Shield-RK {r}%", MARGIN, Shielded(ppo, make_shield(f"reserve{r}"))) for r in (0, 10, 20, 30)]
    rows += [(f"Shield-RK {r}%", 0.0, Shielded(ppo, make_shield(f"reserve{r}"))) for r in (0, 10)]
    return rows


def replays(out, sequences):
    base = config("synthetic", **WINDOW)
    nominal = BatteryEnv(base).noise.nominal
    summary, grid = [], []
    for name, (prefix, logp) in sequences.items():
        check, _ = run_one(base, policy(name), prefix, diagnostics=False)
        if check["failure_step"] != len(prefix):
            raise RuntimeError(f"{name}: PPO replay does not reproduce the found failure.")
        for mode in ("surge", "calm"):
            seq = extend(prefix, base.horizon, mode, nominal)
            for label, margin, controller in controllers(name, seq):
                c = base if margin is None else replace(base, shield_margin=margin)
                result, rows = run_one(c, controller, seq)
                summary.append({"policy": name, "extension": mode, "controller": label,
                                "margin": "" if margin is None else margin, "failure_log_p": logp,
                                "prefix_steps": len(prefix), **result})
                tag = f"{name}_{mode}_{label.replace(' ', '_').replace('%', '')}" + \
                      ("" if margin is None else f"_m{margin:.3f}")
                (out/"traces"/f"{tag}.json").write_text(json.dumps(rows, allow_nan=False)+"\n")
            for power in O1_POWERS:
                for start in O1_STARTS:
                    result, _ = run_one(base, ConstantSchedule(power, start, base.battery_mw), seq,
                                        diagnostics=False)
                    grid.append({"policy": name, "extension": mode, "power_mw": power, "start_step": start,
                                 **{k: result[k] for k in ("survived", "failure_step", "min_v", "end_soc", "cost")}})
            print(name, mode, "done", flush=True)
    write_csv(out/"summary.csv", summary)
    write_csv(out/"o1_grid.csv", grid)
    return summary


def reserve0_search(out, names):
    jobs = [dict(experiment="shield", controller=n, regime="synthetic", method="mcts", seed=s,
                 shield="reserve0", persist=.25, window=True, soc=.5) for n in names for s in SEARCH_SEEDS]
    return run_parallel(search_one, jobs, out/"search_reserve0.jsonl")


def reserve0_cost(out):
    return run_parallel(cost_one, [(p, "reserve0") for p in ppo_names()], out/"cost_reserve0.jsonl")


def report(summary, searches):
    print("\nReplays (failure step, or OK):")
    labels = list(dict.fromkeys((r["controller"], r["margin"]) for r in summary))
    for mode in ("surge", "calm"):
        print(f"-- {mode}")
        for label, margin in labels:
            rs = [r for r in summary if r["extension"] == mode and (r["controller"], r["margin"]) == (label, margin)]
            cells = ["OK" if r["survived"] else f"f{r['failure_step']}" for r in rs]
            soc = sum(r["end_soc"] for r in rs)/len(rs)
            print(f"{label:18s} m={str(margin):6s} {' '.join(f'{c:>4s}' for c in cells)}  "
                  f"end SoC {soc:.2f}  min V {min(r['min_v'] for r in rs):.4f}")
    ppo = [r for r in summary if r["controller"] == "PPO"]
    print("PPO power-limited steps:", sum(r["power_limited_steps"] for r in ppo),
          "| energy-limited failures:", sum(r["energy_limited_failure"] for r in ppo), "of", len(ppo))
    if searches:
        for b in (6000, 30000):
            found = [at_budget(r, b) for r in searches]
            print(f"MCTS vs Shield-RK 0% at {b}: failure in {sum(f for f, _ in found)}/{len(found)} runs; "
                  f"best log p {[round(p, 1) for f, p in found if f]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/preventability")
    parser.add_argument("--skip-search", action="store_true", help="skip the reserve0 search and cost runs")
    parser.add_argument("--only-cost", action="store_true", help="run only the reserve0 cost runs")
    args = parser.parse_args()
    out = Path(args.out)
    (out/"traces").mkdir(parents=True, exist_ok=True)
    if args.only_cost:
        reserve0_cost(out)
        return
    sequences = load_sequences()
    summary = replays(out, sequences)
    searches = None if args.skip_search else reserve0_search(out, list(sequences))
    if not args.skip_search:
        reserve0_cost(out)
    for name in sequences:
        plot(out, name)
    report(summary, searches)


def plot(out, name, mode="surge"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    lines = [("PPO", None), ("Idle", None), ("O2 hindsight", None), ("Reserve-only 20%", MARGIN),
             ("Shield-RK 0%", MARGIN), ("Shield-RK 20%", MARGIN)]
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 8), sharex=True)
    for label, margin in lines:
        tag = f"{name}_{mode}_{label.replace(' ', '_').replace('%', '')}" + \
              ("" if margin is None else f"_m{margin:.3f}")
        rows = json.loads((out/"traces"/f"{tag}.json").read_text())
        steps = [r["step"] for r in rows]
        style = {"ls": "--"} if label in ("PPO", "Idle") else {}
        axes[0].plot(steps, [r["load_error"] for r in rows], label=label, **style)
        axes[1].plot(steps, [r["soc"] for r in rows], label=label, **style)
        axes[2].plot(steps, [r["min_v"] for r in rows], marker=".", label=label, **style)
    axes[0].set_ylabel("Load error")
    axes[1].set_ylabel("Battery SoC")
    axes[2].set_ylabel("Min bus voltage (pu)")
    axes[2].axhline(.95, color="k", ls="--", lw=1)
    axes[2].set_xlabel("Step (15 min) after 06:00")
    axes[2].legend(fontsize=8, loc="lower left")
    axes[0].set_title(f"{name} failure, surge continued to 14:00")
    fig.tight_layout()
    fig.savefig(out/f"{name}_{mode}.png", dpi=150)
    plt.close(fig)

    grid = pd.read_csv(out/"o1_grid.csv")
    g = grid[(grid.policy == name) & (grid.extension == mode)]
    table = g.pivot(index="power_mw", columns="start_step", values="failure_step").fillna(33)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(table.values, origin="lower", aspect="auto", cmap="viridis", vmin=1, vmax=33)
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_xlabel("Discharge starts after step k")
    ax.set_ylabel("Constant discharge (MW)")
    ax.set_title(f"O1 hindsight schedules, {name}, {mode}: failure step (33 = survived)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out/f"o1_{name}_{mode}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
