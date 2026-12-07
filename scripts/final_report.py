"""LaTeX tables and figures for the report from results/final.

Usage: python scripts/final_report.py [OUT]   (default OUT: ../report_overleaf)
Writes OUT/tables/{cost,search,shield,daily,threshold}.tex and OUT/figures/{search,trajectory}.pdf.
"""

import json
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from grid_ast.env import BatteryEnv
from grid_ast.evaluate import wilson
from grid_ast.search import replay
from scripts.final import ROOT, WINDOW, config, policy
from scripts.final_tables import at_budget, group

warnings.filterwarnings("ignore", "All-NaN")   # best log p is undefined before the first failure
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../report_overleaf")
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#52514e"
SHIELDS = [(None, "None"), ("reserve10", "Reserve 10\\%"), ("reserve20", "Reserve 20\\%"),
           ("reserve30", "Reserve 30\\%"), ("reserveonly20", "Reserve only, 20\\%")]


def latex(label, caption, columns, header, rows):
    body = "\n".join(" & ".join(map(str, r)) + r" \\" for r in rows)
    return (f"\\begin{{table}}[t]\n\\centering\\small\n\\caption{{{caption}}}\\label{{tab:{label}}}\n"
            f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{' & '.join(header)} \\\\\n\\midrule\n{body}\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def found(rs, b=30000):
    """'k/n (lo--hi\\%)' with a Wilson interval, and the median best log p (-- if most found nothing)."""
    f = [at_budget(r, b) for r in rs]
    k, n = sum(x for x, _ in f), len(f)
    lo, hi = wilson(k, n)
    med = np.median([lp if x else -np.inf for x, lp in f])
    return f"{k}/{n} ({100*lo:.0f}--{100*hi:.0f}\\%)", "--" if not np.isfinite(med) else f"{med:.1f}"


def cost_table(cost):
    cells = defaultdict(list)
    for r in cost:
        cells[group(r["controller"], r["shield"])].append(r)
    rows = []
    for g, rs in cells.items():
        rows.append([re.sub(r"reserve(\d+)", r"shield \1\\%", g),
                     f"{np.mean([r['cost'] for r in rs]):,.0f}", f"{np.mean([r['net_cost'] for r in rs]):,.0f}",
                     f"{100*np.mean([r['end_soc'] for r in rs]):.0f}\\%", f"{np.mean([r['failed_days'] for r in rs]):.1f}",
                     f"{100*np.mean([r['interventions'] for r in rs]):.0f}\\%"])
    days = cost[0]["days"]
    return latex("cost", f"Routine operation on {days} held-out 2019 days (06:00--14:00, initial charge 50\\%). "
                 "PPO rows average five training seeds. Net cost subtracts the change in stored energy at \\$40/MWh.",
                 "lrrrrr", ["Controller", "Cost (\\$)", "Net cost (\\$)", "End charge", "Failed days", "Shield acts"], rows)


def search_table(rows):
    win = [r for r in rows if r["experiment"] == "window"]
    cells = defaultdict(list)
    for r in win:
        cells[(group(r["controller"]), r["regime"], r["method"])].append(r)
    out = []
    for (c, regime, m), rs in sorted(cells.items()):
        f6, _ = found(rs, 6000)
        f30, med = found(rs)
        out.append([c, regime.capitalize(), m.upper(), f6, f30, med])
    return latex("search", "Failures found in the 06:00--14:00 window: searches that found at least one failure "
                 "after 6k and 30k simulator steps (95\\% Wilson interval) and the median best log-likelihood at 30k. "
                 "PPO rows pool five policies $\\times$ five search seeds; baselines use five search seeds.",
                 "lllccr", ["Controller", "Errors", "Search", "Found, 6k", "Found, 30k", "Median $\\log p$"], out)


def shield_table(rows, cost, replays):
    out = []
    for s, name in SHIELDS:
        rs = [r for r in rows if r["regime"] == "synthetic" and r["method"] == "mcts" and r["shield"] == s
              and r["experiment"] in ("window", "shield") and r["controller"].startswith("synthetic")]
        f, med = found(rs)
        rp = [r for r in replays if r["continued"] and r["shield"] == s and r["controller"] == r["failure_of"]
              and r["failure_of"].startswith("synthetic")]
        prevented = f"{sum(r['failure_step'] is None for r in rp)}/{len(rp)}" if rp else "--"
        cs = [r for r in cost if r["controller"].startswith("synthetic") and r["shield"] == s]
        out.append([name, f, med, prevented, f"{np.mean([r['net_cost'] for r in cs]):,.0f}" if cs else "--"])
    return latex("shield", "Shielding the synthetic-error PPO policies. MCTS searches (30k steps) that found a failure "
                 "and median best log-likelihood; each policy's most likely unshielded failure replayed with the shield "
                 "(prevented / replayed); net cost on held-out days.",
                 "lccrr", ["Shield", "Found by MCTS", "Median $\\log p$", "Replays prevented", "Net cost (\\$)"], out)


def daily_table(rows):
    cells = defaultdict(list)
    for r in rows:
        if r["experiment"] == "daily":
            cells[(r["regime"], r["soc"], r["method"])].append(r)
    out = [[g.capitalize(), f"{100*soc:.0f}\\%", m.upper(), *found(rs)] for (g, soc, m), rs in sorted(cells.items())]
    return latex("daily", "Searches over 24-hour episodes (00:00 start) for the PPO policies at three initial charges, "
                 "30k steps.", "lllcr", ["Errors", "Initial charge", "Search", "Found", "Median $\\log p$"], out)


def threshold_table():
    """Smallest sustained load error that pushes a bus below 0.95 p.u., battery idle or at full discharge."""
    env = BatteryEnv(config("synthetic", **WINDOW))
    env.reset(seed=0)

    def v(t, e, charge):
        env.sim.devices[6].soc = .5
        env._transition(env.sim, t, np.array([e, -1.]), charge)   # no solar
        return env.voltages.min()
    out = []
    for charge, name in ((20, "Full charge (20 MW)"), (10, "Half charge (10 MW)"), (0, "Idle"),
                         (-20, "Full discharge (20 MW)")):
        es = np.round(np.arange(-.5, 3, .01), 2)
        th = min(next((e for e in es if v(t, e, charge) < .95), np.inf) for t in range(96))
        out.append([name, f"{100*th:+.0f}\\%"])
    centers = json.loads(Path("configs/empirical_opsd.json").read_text())["disturbance_model"]["centers"]
    out.append(["\\emph{Largest national load error}", f"+{100*max(c[0] for c in centers):.0f}\\%"])
    return latex("threshold", "Smallest load error relative to forecast (no solar) that causes an under-voltage at the "
                 "worst time of day for each battery action, and the largest load error in the national-data model.",
                 "lr", ["Battery", "Load error needed"], out)


def search_figure(rows):
    rs = {m: [r for r in rows if r["experiment"] == "window" and r["method"] == m and r["controller"].startswith("synthetic")]
          for m in ("mc", "mcts")}
    b = np.linspace(0, 30000, 301)
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for m, color, name in (("mcts", BLUE, "MCTS"), ("mc", ORANGE, "Monte Carlo")):
        frac = [np.mean([at_budget(r, x)[0] for r in rs[m]]) for x in b]
        ax[0].plot(b/1000, frac, color=color, lw=2, label=name)
        if m == "mcts":
            lp = np.array([[at_budget(r, x)[1] if at_budget(r, x)[0] else np.nan for x in b] for r in rs[m]])
            ax[1].plot(b/1000, np.nanmedian(lp, 0), color=color, lw=2)
            ax[1].fill_between(b/1000, np.nanmin(lp, 0), np.nanmax(lp, 0), color=color, alpha=.2, lw=0)
    ax[0].set(xlabel="Simulator steps (thousands)", ylabel="Searches with a failure", ylim=(-.03, 1.03))
    ax[0].legend(frameon=False, loc="center right")
    ax[1].set(xlabel="Simulator steps (thousands)", ylabel="Best failure log-likelihood")
    ax[1].text(.97, .05, "MCTS: median and range\n(Monte Carlo found none)", transform=ax[1].transAxes, ha="right",
               fontsize=8, color=GRAY)
    finish(fig, ax, OUT/"figures"/"search.pdf")


def trajectory_figure(rows):
    best = max((r for r in rows if r["experiment"] == "window" and r["controller"].startswith("synthetic")
                and r["best_sequence"]), key=lambda r: r["best_log_probability"])
    c = config("synthetic", **WINDOW)
    fig, ax = plt.subplots(1, 3, figsize=(7, 2.3))
    for shield, color, name in ((None, ORANGE, "No shield"), ("reserve10", BLUE, "Shield, 10% reserve")):
        t = replay(c, policy(best["controller"]), best["best_sequence"], shield or False, continue_nominal=True)
        hours = [6 + x["elapsed"]/4 for x in t]
        if shield:                                   # the shielded replay runs to 14:00
            ax[0].plot(hours, [100*x["residual"][0] for x in t], color=GRAY, lw=2)
        ax[1].plot(hours, [100*x["soc"] for x in t], color=color, lw=2, label=name)
        ax[2].plot(hours, [min(x["voltages"]) for x in t], color=color, lw=2)
        if t[-1]["voltage_failure"]:
            ax[2].plot(hours[-1], min(t[-1]["voltages"]), "x", color=color, ms=8, mew=2)
    ax[2].axhline(.95, color=GRAY, lw=1, ls="--")
    ax[0].set(ylabel="Load above forecast (%)", xlabel="Hour")
    ax[1].set(ylabel="Battery charge (%)", xlabel="Hour", ylim=(-3, 103))
    ax[2].set(ylabel="Lowest bus voltage (p.u.)", xlabel="Hour")
    ax[1].legend(frameon=False, fontsize=8)
    finish(fig, ax, OUT/"figures"/"trajectory.pdf")
    return best


def finish(fig, ax, path):
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.25, lw=.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def main():
    cost = [json.loads(l) for l in open(ROOT/"cost.jsonl")]
    rows = [json.loads(l) for l in open(ROOT/"search.jsonl")]
    replays = json.loads((ROOT/"replay.json").read_text()) if (ROOT/"replay.json").exists() else []
    (OUT/"tables").mkdir(parents=True, exist_ok=True)
    for name, text in (("cost", cost_table(cost)), ("search", search_table(rows)),
                       ("shield", shield_table(rows, cost, replays)), ("daily", daily_table(rows)),
                       ("threshold", threshold_table())):
        (OUT/"tables"/f"{name}.tex").write_text(text)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRAY, "pdf.fonttype": 42})
    search_figure(rows)
    best = trajectory_figure(rows)
    print("trajectory:", best["controller"], best["seed"], round(best["best_log_probability"], 2))


if __name__ == "__main__":
    main()
