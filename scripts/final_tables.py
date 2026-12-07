"""Tables for the final report from results/final (or results/final_small with --small).

Usage: python scripts/final_tables.py [--small]   -> prints markdown and writes tables.md
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from grid_ast.evaluate import wilson

ROOT = Path("results/final_small" if "--small" in sys.argv else "results/final")
BUDGETS = (6000, 30000)


def group(name, shield=None):
    g = {"idle": "Idle", "rule": "Price rule"}.get(name) or f"PPO-{name.split('_')[0]}"
    return g + (f" + {shield}" if shield else "")


def at_budget(row, b):
    """(failure found?, best log p) using only the first b simulator steps."""
    seen = [h for h in row["history"] if h[0] <= b]
    best = seen[-1][2] if seen else None
    return best is not None, best


def fmt(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.1f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def cost_table(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[group(r["controller"], r["shield"])].append(r)
    out = []
    for g, rs in cells.items():
        sampled = defaultdict(list)
        for r in rs:
            for regime, s in r["sampled"].items():
                sampled[regime].append(s["failure_rate"])
        risk = "; ".join(f"{regime} {np.mean(v):.3f}" + (f" [{min(v):.3f}-{max(v):.3f}]" if len(v) > 1 else "")
                         for regime, v in sampled.items())
        out.append([g, f"{np.mean([r['cost'] for r in rs]):,.0f}", f"{np.mean([r['net_cost'] for r in rs]):,.0f}",
                    f"{100*np.mean([r['end_soc'] for r in rs]):.0f}%", f"{np.mean([r['failed_days'] for r in rs]):.1f}",
                    f"{100*np.mean([r['interventions'] for r in rs]):.0f}%", risk])
    return table(["Controller", "Cost/window ($)", "Net of stored energy ($)", "End charge",
                  "Failed days", "Shield acts", "Failure rate, 200 sampled windows"], out)


def search_table(rows, key):
    cells = defaultdict(list)
    for r in rows:
        cells[key(r)].append(r)
    out = []
    for k, rs in sorted(cells.items(), key=lambda kv: tuple(map(str, kv[0]))):
        stats = []
        for b in BUDGETS:
            found = [at_budget(r, b) for r in rs]
            frac = np.mean([f for f, _ in found])
            med = np.median([lp if f else -np.inf for f, lp in found])
            lo, hi = wilson(int(sum(f for f, _ in found)), len(found))
            stats += [f"{100*frac:.0f}% [{100*lo:.0f}-{100*hi:.0f}]", fmt(med)]
        modes = sorted({m for r in rs for m in r["failure_modes"]})
        out.append(list(k) + [len(rs)] + stats + [", ".join(modes) or "--"])
    return out


def main():
    md = []
    cost = [json.loads(l) for l in open(ROOT/"cost.jsonl")]
    md += ["## Cost on held-out 2019 days (06:00-14:00) and sampled failure rate", cost_table(cost)]
    rows = [json.loads(l) for l in open(ROOT/"search.jsonl")]
    head = ["Runs", "Failure found, 6k", "Median best log p, 6k", "Failure found, 30k", "Median best log p, 30k", "Modes"]
    win = [r for r in rows if r["experiment"] == "window"]
    md += ["## MC vs MCTS (06:00-14:00 window)",
           table(["Controller", "Errors", "Method"] + head,
                 search_table(win, lambda r: (group(r["controller"]), r["regime"], r["method"])))]
    sh = [r for r in rows if r["experiment"] in ("window", "shield") and r["controller"] not in ("idle", "rule")]
    md += ["## Shield: searches against shielded PPO",
           table(["Errors", "Shield", "Method"] + head,
                 search_table(sh, lambda r: (r["regime"], r["shield"] or "none", r["method"])))]
    pers = [r for r in rows if r["method"] == "mcts" and not r["shield"] and r["experiment"] in ("window", "no_persistence")
            and r["controller"] not in ("idle", "rule")]
    md += ["## MCTS with and without persistent rollouts",
           table(["Errors", "Persistence"] + head, search_table(pers, lambda r: (r["regime"], r["persist"])))]
    day = [r for r in rows if r["experiment"] == "daily"]
    md += ["## 24-hour episodes, initial charge 15/50/75%",
           table(["Errors", "Initial charge", "Method"] + head,
                 search_table(day, lambda r: (r["regime"], f"{100*r['soc']:.0f}%", r["method"])))]
    replays = json.loads((ROOT/"replay.json").read_text()) if (ROOT/"replay.json").exists() else []
    cells = defaultdict(list)
    for r in replays:
        if r["continued"]:
            cells[(group(r["controller"]) if r["controller"] in ("idle", "rule") else "PPO", r["shield"] or "none")].append(r)
    md += ["## Replaying each policy's most likely failure (continued to 14:00)",
           table(["Controller", "Shield", "Failures replayed", "Still fail", "Mean end charge"],
                 [[c, s, len(v), sum(x["failure_step"] is not None for x in v),
                   f"{100*np.mean([x['end_soc'] for x in v]):.0f}%"] for (c, s), v in sorted(cells.items())])]
    text = "\n\n".join(md) + "\n"
    (ROOT/"tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
