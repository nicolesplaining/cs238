# Project overview for reviewers

Adaptive stress testing (AST) of a learned battery controller on a small AC power network. This page describes what the code does, how it is organised, where the results are, and how to reproduce them. The report's results come from commit `8f2197d`, tagged [`paper-results`](https://github.com/nicolesplaining/cs238/tree/paper-results).

## The problem

A 20 MW / 100 MWh battery sits on Gym-ANM's six-bus test network (three loads, a 30 MW solar farm, a 50 MW wind farm, a grid connection). Every 15 minutes a controller sets battery power to cut the cost of grid imports under a time-of-use tariff ($40/MWh, or $120/MWh from 08:00 to 11:00 and 18:00 to 21:00). It acts on forecasts, and the true load and solar output differ from them. A **failure** is any bus voltage (buses 1–5) leaving 0.95–1.05 p.u.

The question: for a fixed, trained controller, **what is the most likely sequence of forecast errors that causes a voltage failure?** AST treats the errors as an adversary's actions and searches for the failure path with the highest log-probability. We compare Monte Carlo tree search (MCTS) with plain Monte Carlo (MC) sampling at an equal simulator budget, and test whether a safety shield makes failures harder to find.

## Repository layout

```
grid_ast/              the package
  model.py             Config (all settings), synthetic AR(1) error model, tariff
  empirical.py         data-fitted 25-state Markov error model
  calibrate.py         downloads German grid data (OPSD) and fits the Markov model
  physics.py           Gym-ANM simulator with a restricted, faster power-flow backend
  env.py               BatteryEnv: Gymnasium environment that exposes every random draw
  policies.py          idle and price-rule baselines, frozen PPO, ForecastShield, ReserveShield
  train.py             PPO training (Stable-Baselines3)
  search.py            AST: MCTS and MC, failure replay
  evaluate.py          paired Monte Carlo evaluation, Wilson intervals
  historical.py        replay of measured 2019 error traces
scripts/
  final.py             runs every experiment: train | cost | search | replay | all
  final_tables.py      markdown tables from results/final
  final_report.py      LaTeX tables and figures from results/final
tests/                 32 tests (pytest)
configs/
  empirical_opsd.json  default settings plus the fitted Markov model (written by calibrate.py)
results/final/         trained policies and every result used in the report
pyproject.toml         package and pinned dependencies
requirements-lock.txt  full locked environment
```

## Architecture

The layers depend only on the layers below them:

```
scripts/final.py                     experiment orchestration
  train.py · search.py · evaluate.py · historical.py
    policies.py                      controllers and shields
      env.py (BatteryEnv)
        model.py · empirical.py · physics.py (Gym-ANM)
```

### One environment step

The order matters, because it keeps the stress test fair: the controller commits before it sees the next disturbance.

1. The **controller** reads a 19-number observation (power flows, state of charge, bus voltages, current forecast errors, time features, next-step forecasts) and returns an action in [−1, 1], scaled to ±20 MW (positive = charge). A **shield**, if present, may replace the action.
2. The **disturbance** is chosen: sampled (evaluation, MC, training), picked by the search tree (MCTS), or read from a measured 2019 trace (historical replay).
3. The error model turns it into load and solar **residuals**, which adjust Gym-ANM's base profiles.
4. The **physics** layer clips the battery command to what its charge allows and solves the AC power flow (Newton–Raphson; reactive power fixed at 0).
5. The environment computes **cost** (0.25 h × (tariff × imports + $2/MWh × |battery MW|)), checks voltages, and records failure, severity and the disturbance's log-probability.

`BatteryEnv` has three entry points: `step(action)` samples the disturbance; `step_disturbance(action, x)` takes a disturbance index from the search and returns log p(x); `step_residual(action, r)` takes a measured residual.

### Error models

Both expose the same interface, so the environment, shields and search don't need to know which one is active.

| | Synthetic (`model.Disturbances`) | Data-fitted (`empirical.MarkovDisturbances`) |
|---|---|---|
| Adversary's action | A shock of −1, 0 or +1 for each of load and solar: 9 choices | The next residual state: 25 choices (5 load bins × 5 solar bins) |
| Dynamics | AR(1), ρ = (0.8, 0.7), σ = (0.18, 0.25) | Transition matrix per 6-hour time-of-day period |
| Probabilities | Fixed: ±1 shocks with p = 0.1 each | Fitted from counts with smoothing |
| Source | Assumed | German national load and solar errors, 2017–18 (OPSD); 2019 held out |

### Controllers and shields (`policies.py`)

- `IdlePolicy` never uses the battery. `RulePolicy` discharges fully before expensive steps (while charge > 15%) and otherwise charges at half power (while charge < 75%).
- `PPOPolicy` loads a frozen Stable-Baselines3 policy and acts deterministically.
- `ForecastShield` (the original shield) scales the action toward zero when a one-step voltage forecast is unsafe.
- `ReserveShield` (Shield-RK, used in the final results) holds an energy reserve (10, 20 or 30%) while the idle forecast is safe. When even an idle battery is forecast to leave the band, it replaces the action with the smallest discharge (or charge) whose forecast is safe, which may draw on the reserve. With `ration=False` it keeps only the reserve, as an ablation. `make_shield("reserve20")`, `make_shield("reserveonly20")` and similar names select variants.

Shields only use the expected next error, never the adversary's actual choice, and all look-ahead runs on a copy of the simulator.

### Search (`search.py`)

- **Score** (Lee et al., 2020): a failing path scores its log-probability; a non-failing path scores its log-probability minus a penalty larger than any path's log-probability, minus a term for its distance from the voltage limits.
- **MCTS**: UCB1 selection (exploration 0.3). With probability 0.25 a rollout repeats one randomly chosen disturbance to the end ("persistent rollout"), so it can reach sustained surges. Paths are still scored with their true probabilities.
- **MC**: samples every step from the error model.
- **Budget** counts environment transitions, including replaying the tree prefix, so MC and MCTS get equal work. Results record the best failure, its sequence and log-probability, failure counts and modes, and a history used for 6k and 30k readouts from the same run.
- `replay` re-runs a sequence to confirm a failure; `continue_nominal=True` extends it with no-surprise errors to the end of the window, so a failure the shield only delays still counts.

## Experiments (`scripts/final.py`)

| Setting | Value |
|---|---|
| Policies | PPO, MLP [64, 64], 5 seeds (7, 17, 27, 37, 47) × 2 error models; 262,144 steps on 24-hour episodes with random start time and charge; final checkpoint only. Reward = −cost/1000 − 3000 × voltage severity, plus stored energy credited at $40/MWh at episode end |
| Stress window | 06:00–14:00 (32 steps), 50% initial charge |
| Search | MC and MCTS, 30,000 transitions (6,000 read off the same runs), search seeds 8100–8104, persistence 0.25; each PPO searched under its own training error model |
| Shield searches | Reserve 20% (MC and MCTS), reserve 10% and 30% and reserve-only 20% (MCTS) |
| Other searches | MCTS without persistent rollouts; 24-hour episodes at 15/50/75% initial charge |
| Replays | Each policy's most likely window failure, with every shield, continued to 14:00 |
| Routine operation | 362 complete held-out 2019 days, plus 200 sampled windows per controller |

The protocol, including the success criteria, was written to `results/final/protocol.json` before the full run.

### Outputs (`results/final/`)

| File | Contents |
|---|---|
| `training/{synthetic,empirical}/seed*/` | `ppo.zip`, config, training logs, `training.json` (steps, time, library versions) |
| `search.jsonl` | 740 search runs, one JSON object each |
| `replay.json` | Shield replays of each policy's most likely failure |
| `cost.jsonl` | Cost and failure rates on the 2019 days and on sampled windows |
| `protocol.json` | Pre-registered settings and success criteria |
| `run.log` | Progress log of the full run |

## Main results

From `results/final`. Interval brackets are Wilson 95% intervals.

- **MCTS finds rare failures that MC misses.** Against synthetic-trained PPO, MCTS finds a failure in 25/25 runs (median best log p −41.3 at 30k), and MC in 0/25. Without persistent rollouts MCTS also finds none.
- **The failure mode** is a sustained load surge (load ~85% above forecast). The battery's discharge holds bus 5 up until its energy runs out, and then the voltage drops below 0.95.
- **The reserve shield prevents the found failures.** Each policy's most likely failure is prevented in 5/5 replays with every reserve level, against 1/5 for the original shield and 1/5 for reserve-only.
- **A larger reserve makes failures easier to find.** MCTS finds failures in 0/25 runs at a 10% reserve, 7/25 at 20%, 20/25 at 30%, and 25/25 with reserve-only.
- **Safety has a cost.** On the 2019 days, synthetic-trained PPO costs $4,142 per window unshielded and $5,178 / $6,238 / $7,308 with a 10 / 20 / 30% reserve ($4,525 to $6,524 net of stored energy). For comparison, the price rule costs $5,104 and idle $10,275.
- **No failures appear under the data-fitted model**, for any controller or search, at 30k. Its largest load-error state is +8%, while an idle battery needs about +71% to fail.
- **Real days:** two synthetic-trained policies failed on one 2019 day each; no shielded policy failed.

`python scripts/final_tables.py` prints all the tables.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
python -m pytest -q                      # 32 tests, a few seconds
```

The report's runs recorded Python 3.10 (numpy 2.2.6, torch 2.14.1) in `training.json`; `requirements-lock.txt` pins newer versions. With the lock file on Python 3.12, a re-run cost row matched the committed result to floating-point precision.

**Data.** The routine-operation step needs `data/opsd_residuals.npz`, which is derived from Open Power System Data (time series, version 2020-10-06) and is not committed. `calibrate.py` downloads the CSV (about 112 MB), checks its SHA-256, refits the model and writes the cache. To leave the committed config untouched, send the config and report elsewhere:

```bash
python -m grid_ast.calibrate --source data/time_series_15min_singleindex.csv \
    --cache data/opsd_residuals.npz --config /tmp/empirical_opsd.json --report /tmp/calibration.json
```

**Experiments.** `--small` runs one policy per error model and two search seeds into `results/final_small/` (gitignored), which checks the pipeline without overwriting the committed results:

```bash
python scripts/final.py all --small
python scripts/final_tables.py --small
```

The full run is `python scripts/final.py all`. It writes to `results/final/` and overwrites the committed results, apart from training, which is skipped when `ppo.zip` exists. Training took about 8 minutes per policy on one CPU thread; searches run 8 in parallel.

## Limitations

- **AST returns the most likely failure found, not a failure probability.** The failures found under the synthetic model are very unlikely: the most likely one has log p −36.3, about 10⁻¹⁶ for that path.
- **The synthetic model's shock sizes are assumptions.** It allows sustained load errors near +90%; the failures need load about 85% above forecast, roughly 6 long-run standard deviations.
- **"No failures under the data model" is not "safe".** The model's tail bins compress extreme errors.
- **Not a real feeder.** National German errors are transferred onto Gym-ANM's test network and base profiles. All loads share one error, wind is deterministic, and reactive power is fixed at 0.
- **The 24-hour searches are insensitive to starting charge,** because PPO fills the battery overnight before the morning surge.
- **Five training seeds per error model;** intervals are exploratory.

## History

- `c6ea430` to `ec79dfd` (Nov 2026): environment, models, search, and two earlier experiment rounds (one policy, then ten policies with 65,536 training steps).
- `fc2aef9`: shield check on the round-2 failures. The original shield never intervened, which motivated the reserve-and-rationing shield.
- `8f2197d` (`paper-results`): the final experiments above. It removes the earlier runners and results, which remain available at `fc2aef9`.
- Branch `shield-preventability`: follow-up analysis of the shield on the final policies (not part of the report).
