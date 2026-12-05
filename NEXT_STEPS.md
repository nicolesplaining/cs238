# cs238 Grid AST: Plan to finish

A living plan. Tick boxes as work lands, add a line to the **Log** at the bottom, and keep **Current status** up to date.

- **Sources:** proposal (3 pages), status update, TA feedback, the repo at `ec79dfd` (2026-11-16), and the Tier 1a runs (2026-12-04).
- **Owners:** blank so the team can assign.
- **Git:** `.gitignore` excludes `*.md`, so this file stays local unless you run `git add -f NEXT_STEPS.md`.
- **Labels:** **[measured]** is from code or runs; **[inference]** is reasoning not yet tested.

---

## 0. Current status (update this first)

| Item | State |
|---|---|
| Last commit on `origin/main` | `ec79dfd`, 2026-11-16 (checked 2026-12-04) |
| Status-update milestones (Nov 20, Nov 27, Dec 2) | **None committed.** If teammates have local work, push it and update this table. |
| Planned final-report date in the status update | Dec 4 |
| Actual course deadline | _fill in_ |
| Tests | 30 passing at `06da654`. Also 30 passing on 2026-12-04 in a local `.venv` (Python 3.12, from `requirements-lock.txt`) |
| Tier 1a | **Done 2026-12-04.** The current shield has no effect |
| Tier 1b | Not started. Expanded spec below |

Because the dated milestones have slipped, this plan is ordered by **priority tier** rather than by date. Do Tier 1 completely before starting Tier 2.

---

## 1. Where we stand against the proposal's success criteria

| Proposal goal | Evidence so far | Gap |
|---|---|---|
| AST finds failures more efficiently than MC | **[measured]** Synthetic errors: MCTS found failures for 5/5 policies, MC for 0/5, at 6k steps (v1 and v2; matched again in 1a). | Covers only the synthetic model. The national-data model found nothing at 6k. |
| **The shield measurably reduces the likelihood of the most likely failure** | **[measured]** Not shown. The current shield gives identical results to no shield: same failures, same MCTS numbers, 0 interventions. | **Biggest open piece and the TA's top priority.** Needs a redesigned shield (1b → 1c → 1d). |
| Metrics: failures per budget, best log-likelihood, distinct failure modes, change with shield | **[measured]** The first three are recorded for unshielded PPO. | "Change with shield" is missing. Distinct failure modes so far: 1 (bus 5 low under a load surge). |

### What the failures actually are (after 1a)
- **Shape [measured]:** every best failure is a sustained **load surge**: disturbance `7` (load +1 kick, solar 0) repeated. Load error builds toward +0.88, which is close to the model's limit of +0.9.
- **Mechanism [measured]:**
  - PPO discharges at the full 20 MW from about step 5. That keeps bus 5 about 14 mV *higher* than an idle battery would.
  - The battery empties after about 11 steps, and then bus 5 sags below 0.95.
  - On the same sequences, **idle fails at step 9 (step 12 for seed 47), the rule at step 7, and PPO not until steps 17–21.**
  - So the battery is what *delays* the failure, and its **energy** is the limiting factor. PPO's profit-seeking is not the cause.
- **Why the current shield can't help [measured]:**
  - It can only shrink an action toward zero, which lowers voltage here.
  - Its forecast for full discharge (~0.966) stays above its 0.955 threshold until the battery is empty.
  - Once the battery is empty, every action looks the same, so it records no intervention.
- **How likely these failures are [inference, simple arithmetic]:**
  - The best log-probability, −42.9, means a probability of about 2×10⁻¹⁹ for that exact sequence.
  - The synthetic load error's long-run standard deviation is about 0.13 (σ = 0.18, ρ = 0.8, kicks ±1 with probability 0.1 each), so +0.88 is about 6.6 standard deviations.
  - The most likely failure found is extremely rare even under our own synthetic model. Put this in the discussion.

---

## 2. Tier 1: must do (the core result)

### 1a. Quick win: current shield on known failures. DONE 2026-12-04
- [x] Replayed the five v2 synthetic failures with and without the current shield.
- [x] Ran MC and MCTS against shielded synthetic-trained policies (v2 had only shielded the empirical ones). Settings: 6,000 steps, search seed 8100, persistence 0.25.
- [x] Replayed the same sequences with idle and rule controllers. This was extra, not originally planned.
- Outputs are committed in `results/v3/tier1a/shield_replay/` and `results/v3/tier1a/shield_search/` (originally written to the gitignored `runs/…/current/`).

Commands used, for reproducibility:
```bash
for s in 7 17 27 37 47; do
  python -m grid_ast.cli replay --model results/v2/training/synthetic/seed$s/ppo.zip \
    --result results/v2/search/synthetic/seed$s/mcts_raw.json \
    --preserve-training-timebase --shield --out runs/shield_replay/current/seed$s/shield
  python -m grid_ast.cli benchmark --model results/v2/training/synthetic/seed$s/ppo.zip \
    --config results/v2/search/synthetic/seed$s/config.json --preserve-training-timebase \
    --budget 6000 --seeds 8100 --persistent-rollout-probability .25 \
    --out runs/shield_search/current/seed$s
done
```

#### 1a results
**Replays.** All five reproduce the committed v2 results exactly.

| Policy seed | Committed failure (steps, log p) | No shield | Current shield | Shield interventions | Charge at failure | Idle, same sequence | Rule, same sequence |
|---|---|---|---|---|---|---|---|
| 7 | 17, −42.94 | fails at 17, bus 5 low, 0.9485 | fails at 17, 0.9485 | 0 | 0% | fails at 9 | fails at 7 |
| 17 | 17, −42.94 | fails at 17, 0.9485 | fails at 17, 0.9485 | 0 | 0% | fails at 9 | fails at 7 |
| 27 | 21, −53.04 | fails at 21, 0.9492 | fails at 21, 0.9492 | 0 | 0% | fails at 9 | fails at 7 |
| 37 | 19, −47.99 | fails at 19, 0.9484 | fails at 19, 0.9484 | 0 | 0% | fails at 9 | fails at 7 |
| 47 | 18, −43.38 | fails at 18, 0.9486 | fails at 18, 0.9486 | 0 | 0% | fails at 12 | fails at 7 |

**Search.** Shielded results are identical to unshielded, and the unshielded results match the committed `results/v2/search_summary.csv`.

| Policy seed | MC, no shield | MC + shield | MCTS, no shield: failures / best log p | MCTS + shield: failures / best log p |
|---|---|---|---|---|
| 7 | 0 | 0 | 18 / −42.94 | 18 / −42.94 |
| 17 | 0 | 0 | 23 / −42.94 | 23 / −42.94 |
| 27 | 0 | 0 | 11 / −53.04 | 11 / −53.04 |
| 37 | 0 | 0 | 14 / −47.99 | 14 / −47.99 |
| 47 | 0 | 0 | 22 / −43.38 | 22 / −43.38 |

**Step trace, seed 17** (bus voltages are the shield's own one-step forecasts):

| Step | PPO action | Charge before | Forecast min V, PPO action | Forecast min V, idle | Actual min V | Load error |
|---|---|---|---|---|---|---|
| 1 | +1.00 (charge) | 0.50 | 0.9929 | 0.9943 | 0.9916 | +0.18 |
| 5 | −0.48 | 0.63 | 0.9787 | 0.9730 | 0.9742 | +0.61 |
| 8 | −1.00 | 0.49 | 0.9669 | 0.9527 | 0.9648 | +0.75 |
| 12 | −1.00 | 0.27 | 0.9659 | 0.9515 | 0.9638 | +0.84 |
| 16 | −1.00 | 0.05 | 0.9634 | 0.9510 | 0.9613 | +0.87 |
| 17 | −1.00 | 0.00 | 0.9510 | 0.9510 | **0.9485** | +0.88 |

The forecast runs 2–3 mV optimistic compared with reality, because it assumes the average next error while the adversary picks a +1 kick.

---

### 1b. Can these failures be prevented, and by what kind of rule? (~2–3 h total: ~2 h code, minutes of compute, ~30 min write-up)

#### Why this step exists
1a showed that the current shield can't act on this failure. Before building a new shield (1c), we need to know three things. 1b answers them cheaply, on the five known failure sequences, before any MCTS is spent.
1. **Is prevention physically possible?** If no battery schedule can keep bus 5 at or above 0.95 under these sequences, no shield can work. The honest claim then becomes "delays failure / lowers its likelihood".
2. **If it is possible, what's the limit: power or energy?** 1a suggests energy: full discharge holds voltage, but the battery runs out.
3. **Can a rule that only uses information available in real time get close to what's possible?** A real-time rule sees forecasts, not the future. If it can, that rule becomes the 1c shield.

1b also adds one item the proposal implies but we haven't measured: **how much of the failure is caused by the controller.** Idle fails *earlier* than PPO on these sequences, so we should compare the most likely failure of each controller under AST.

#### Goals and what each outcome means

| Question | Measured by | Outcome → consequence for the plan |
|---|---|---|
| G1. Is it feasible at all? | Best "perfect hindsight" schedule (O1/O2 below) survives the full window? | **Yes** → continue to G2. **No** → the failure can't be prevented. The 1c shield aims for delay only, and the report says the failure is disturbance-driven. |
| G2. Power- or energy-limited? | At each step, can full 20 MW discharge hold 0.95 (power), and is there enough charge to keep doing it (energy)? | **Energy** (expected from 1a) → the shield should *ration* discharge. **Power** → a bigger battery or reactive power would be needed; note as a limitation. |
| G3. Does a real-time rule work? | K1/K2 survive the same sequences? | **K1 works** → build it as the 1c shield. **Only K2 works** → 1c uses the pessimistic forecast. **Neither but the hindsight schedule works** → the forecast is too poor; the report says prevention needs foresight the controller doesn't have. |
| G4. Cost of rationing | Cost over the window, compared with PPO, for each candidate that survives | Sets expectations for 1d's cost-of-safety measurement. |
| G5. Who causes the failure? | MCTS best log p for idle and rule vs PPO, same budget | Idle's best failure **more likely** than PPO's → PPO is *more* robust than doing nothing. That's a positive result about the learned controller, and the shield result reads as "on top of" that. |

#### Hypothesis to write down before running [inference]
- **Window:** the hard part is roughly steps 5–23 (07:15–11:45). Base load sits at a 40 MW plateau until about 11:00, then drops toward 22 MW while solar rises to 22–30 MW. After that, voltage should recover on its own.
- **Energy available:** the battery has about 55–63 MWh entering the surge. At 90% efficiency, one step at P MW uses P × 0.25 / 0.9 MWh. So it can sustain about **11–12 MW for 18 steps**, against 20 MW for only about 11 steps.
- **Power needed:** from the trace, voltage rises about 0.7 mV per MW. Idle sits about 1–3 mV below 0.950, so holding **0.950 needs about 2–5 MW** and holding **0.955 needs about 7–12 MW**.
- **Prediction:** prevention is feasible on these sequences with a 0.950 target, and borderline with a 0.955 target. A "ration only what's needed" rule (K1) should survive. PPO + reserve-only (R) should fail *earlier* than plain PPO, because it withholds energy while the voltage is already falling.

#### Design decisions (settle before coding)
1. **Extending sequences past the failure step.** The committed sequences stop at the failure (17–21 steps), but survival has to be judged over the full 32-step window. Run both extensions and report them separately:
   - **E-surge:** repeat the last disturbance (`7`) to step 32. Worst case: the surge never ends.
   - **E-calm:** use the no-kick disturbance (`4`) after the original failure step. The error then decays at ρ = 0.8 per step.

   Record the extended sequence's log p for each, so it's clear how much less likely E-surge is.
2. **Voltage target for rationing rules:** run both 0.950 (exact limit) and 0.955 (current shield margin).
3. **Window and initial state:** same as v2 search. Start step 24, horizon 32, initial charge 0.5, synthetic config from `results/v2/search/synthetic/seed{s}/config.json`, `env.reset(seed=0)`.
4. **Which policy for wrapped variants:** the same PPO seed whose failure is being replayed, with `preserve_training_timebase=True`.
5. **Sequences:** the five v2 synthetic best failures. Optionally the v1 failure (`results/failure_replay.json`) as a sixth check.

#### Controllers to compare

| ID | Controller | Real-time? | Purpose |
|---|---|---|---|
| P | PPO (frozen) | yes | Reference (1a) |
| I | Idle | yes | Reference (1a) |
| U | Rule | yes | Reference (1a) |
| O1 | **Hindsight constant schedule:** idle until step k, then discharge at constant P MW. Grid search P ∈ {0, 2, …, 20}, k ∈ {0, …, 10} | no, knows the sequence | G1 feasibility; finds the smallest constant P that survives |
| O2 | **Hindsight minimal myopic:** each step, the smallest discharge whose *actual* next-step voltage (true disturbance applied on a copy) is ≥ target, else idle | no, knows the next disturbance | G1/G2; tight upper bound for a step-by-step rule |
| K1 | **Real-time minimal corrective:** each step, if the idle forecast (average error) is below target, use the smallest discharge whose forecast is ≥ target, else idle | **yes** | G3; standalone version of the 1c shield logic |
| K2 | K1 with a **pessimistic forecast:** forecast under the next-step error after disturbance `6` (load +1, solar −1) instead of the average | **yes** | G3; tests whether the 2–3 mV forecast optimism matters |
| P+K1 | **PPO with rationing cap:** use PPO's action, except when the idle forecast is below target. Then replace any PPO discharge larger than K1's minimum with K1's minimum, and raise any PPO charge/idle up to K1's minimum discharge | **yes** | G3/G4; the actual candidate shield (lets PPO earn money when voltage is safe) |
| P+R(r) | **PPO with reserve only:** block discharge that would take charge below r ∈ {0.10, 0.20, 0.30} | **yes** | Tests the status update's reserve idea alone. Predicted to *hurt* in this failure mode |
| P+R(r)+K1 | Reserve, released only by K1 when the voltage needs it | **yes** | The status update's "reserve plus corrective discharge" design |

Rationing candidates use the discharge grid {0, −0.05, −0.10, …, −1.0} × 20 MW: 21 forecasts per step at most. Stop at the first safe level.

#### Implementation
- **New file `grid_ast/preventability.py`** (library code, so 1c can reuse the K1 logic), plus a runner `scripts/preventability.py`.
  - `load_sequences(root="results/v2/search/synthetic")` returns `{seed: (config, sequence, committed_logp)}`.
  - `extend(sequence, horizon, mode)` with `mode ∈ {"surge", "calm"}` returns the extended sequence.
  - `minimal_safe_discharge(env, target, residual=None)`:
    - Uses `env.forecast_voltage` (already does a deep copy and doesn't change the real simulator) over the discharge grid.
    - Returns the smallest safe level, or −1.0 if none is safe.
    - For K2, pass the pessimistic residual `env.noise.evolve(env.residual, 6)`. This needs a small option on `forecast_voltage` to accept an explicit residual. Add the argument with default `None`, so existing behaviour is unchanged.
  - `clairvoyant_step(env, disturbance, target)` (O2): deep-copies `env`, tries each discharge level with `step_disturbance` on the copy, and returns the smallest that keeps the actual min voltage ≥ target.
  - Controller classes with the same `act(env, observation)` interface as `policies.py`. They then plug straight into `search.replay` and later into `search.search`.
  - `run_one(config, controller, sequence)` steps through `env.step_disturbance` and records a per-step trace: action, actual charge MW, charge level, min voltage, which bus, load error, cost, forecast min V (idle and chosen), and whether the step was "load-bearing" (idle forecast below target).
- **Power vs energy check (G2):** at every step of the P and I traces, also forecast the min voltage under full 20 MW discharge, assuming the battery isn't empty. A step is **power-limited** if even that is below 0.95. A failure is **energy-limited** if full discharge would have held but the charge level was 0.
- **Attribution search (G5):** run `search.search(config, IdlePolicy(), "mcts", 6000, 8100, persistent_rollout_probability=.25)` and the same with `RulePolicy()`. These don't depend on the training seed, so one run each covers all five. Save the results to `runs/preventability/attribution_{idle,rule}.json`.
- **Tests (`tests/test_preventability.py`):**
  - `extend` keeps the original prefix and has the right length.
  - `minimal_safe_discharge` returns 0 when idle is already safe.
  - It never changes the real simulator (compare charge level and voltages before and after).
  - O2 on a calm sequence takes no action.
  - K1 with a target of 0 behaves exactly like idle.
- **Outputs:**
  - `runs/preventability/summary.csv`: one row per (seed, extension, target, controller). Columns: survived window, failure step, min V, end charge, MWh discharged, window cost, load-bearing steps, power-limited steps.
  - `runs/preventability/traces/*.json`.
  - A figure `runs/preventability/seed17.png` with three panels: load error, charge level, and min voltage over the step index, for P, I, O2, K1 and P+K1, with a line at 0.95. This is the likely main figure for the report.
  - For O1: a small heatmap of surviving (P, k) pairs for seed 17.

#### Done when
- [ ] Code and tests merged; `python -m pytest -q` passes.
- [ ] `summary.csv` covers 5 seeds × 2 extensions × 2 targets × all controllers.
- [ ] G1–G5 each answered in a short results block below, with **[measured]** labels.
- [ ] The 1c design choice is recorded (which of K1, K2, P+K1 or P+R+K1 to build, and which target), using the decision table above.
- [ ] The hypothesis above is marked confirmed or refuted. Don't rewrite it after the fact.

#### 1b results
_(fill in)_

---

### 1c. Revised shield (~half a day including tests; design fixed by 1b)
Add a new shield class to `grid_ast/policies.py`, reusing `minimal_safe_discharge` from 1b. Leave `ForecastShield` unchanged so v1 and v2 still replay exactly.

**Changes from the earlier plan, after 1a:**
- The key action is **rationing**: discharge only what's needed when the battery is *load-bearing* (idle forecast below target). Scaling down alone, or a reserve alone, isn't enough. Reserve-only is predicted to make this failure happen *sooner*.
- The **trigger** is the *idle* forecast, not the forecast for PPO's action. PPO's action looked safe (0.966) right up until the battery emptied, which is exactly why the current shield never fired.

Variants. Build the one 1b picks, and keep the others as ablations if they're cheap:
- [ ] **Shield-K (rationing cap):** P+K1 from 1b.
- [ ] **Shield-RK (reserve + release):** reserve r ∈ {0.10, 0.20, 0.30}, released only by the rationing rule. This keeps the status update's promised reserve sweep.
- [ ] **Shield-R (reserve only):** an ablation showing why the reserve alone isn't enough.
- [ ] Overvoltage mirror: if a forecast exceeds `v_max − margin`, use the smallest *charge* that fixes it. No overvoltage failures have been found yet, so keep it simple.
- [ ] Forecast type (average or pessimistic) and target (0.950 or 0.955) as chosen in 1b.

Shared:
- [ ] Return the existing `ShieldDecision` and add a `reason` field: `pass`, `scaled`, `rationed`, `reserve`, `corrective`.
- [ ] Tests:
  - no lookahead changes the real simulator
  - action within [−1, 1]
  - the reserve is never broken except by a corrective/rationing release
  - with rationing off and r = 0, it reproduces `ForecastShield` exactly
- [ ] Wiring: replace the `shielded: bool` argument in `search`, `replay`, `evaluate` and `evaluate_history` with `shield=None | ForecastShield() | NewShield(...)`, keeping `shielded=True` as an alias for the old shield. Add `--shield-type` and `--reserve` to `cli.py`.

### 1d. Did the revised shield help? (compute ~1–1.5 h in parallel; mostly writing)
On the 5 synthetic-trained policies, for each shield variant chosen in 1c:
- [ ] **Replay** the 5 known failures (both extensions): avoided, delayed by how many steps, or unchanged.
- [ ] **MCTS against the shielded controller** at 6,000 and 30,000 steps with search seeds 8100–8104. 8100 matches v2 and 1a; the other four are new. Compare against no shield and the current shield on:
  - policies with a failure found
  - failures per 1k steps
  - **best log-probability** (the proposal's headline metric)
  - step at which the first failure appears
  - failure step
  - distinct failure modes. **Watch for new modes the shield creates**, such as running empty earlier in a different scenario, or overvoltage.
- [ ] Report power-flow counts. The new shield runs up to ~21 extra forecasts per step, and the budget counts environment steps, not power-flow solves.
- [ ] **Cost of safety:** run the shielded controllers on the 362 historical days and 200 simulated episodes. Report the change in cost against PPO and against the rule baseline (PPO currently saves 22–24% vs the rule).

**Success definition (fixed now, before results):** the revised shield helps if, at equal budget and across the 5 policies, it gives **either** a lower best log-probability **or** fewer policies with any failure found within the 32-step window, compared with no shield. Report every variant and reserve level run, with no picking after the fact. If no failure is found against the shield, say "none found at 30k" and don't claim it's safe.

### 1e. 30k budget for the national-data model (compute only)
TA: "the higher 30k budget for the national-data model also makes sense."
- [ ] MC vs MCTS on the 5 empirical-trained policies at 30,000 steps, search seeds 8100–8104, with and without the 1c shield. Pick the variant in advance; for Shield-RK, use r = 0.20.
- [ ] If there are **still no failures**, report it as a finding together with its likely cause **[inference]**: the 5-bin fitted model's top load bin is one value (the average of the top 5% of errors), so it can't build a sustained +0.88 surge. Combined with the plausibility arithmetic in §1, the honest reading is that under realistic forecast errors the failures we found need errors far outside anything observed. That's not the same as "safe".
- [ ] Optional (Tier 2): finer tail bins, for example extra 1% and 99% edges. The policies stay the same; only the error model is re-fitted.

---

## 3. Tier 2: should do if Tier 1 is finished

- [ ] **Sensitivity checks** for MCTS vs MC: budgets 2k/6k/30k, persistence 0 vs 0.25 (v1 already has both), exploration constant 0.1/0.3/1.0.
- [ ] **Cross-regime search:** synthetic-trained policies under the national-data model and the reverse.
- [ ] **24-hour episodes** at 15%, 50% and 75% starting charge (status update, Nov 20). Use the 30k budget, since rollouts are 3× longer.
- [ ] **Solar-driven failures:** the proposal emphasised "sharp drops for passing clouds", but every failure found is load-driven. Restrict the adversary to solar-only disturbances (`3`, `4`, `5`) for one MCTS run per policy to check whether a solar failure exists. This needs a small `allowed_actions` option in `search`.
- [ ] **Failure-mode catalogue** by bus, high vs low, and disturbance pattern.

## 4. Tier 3: cut unless there is real time left
Say in the report that these were descoped and why.
- Separate errors at each load bus (proposal §3). The synthetic choice set grows from 9 to 81, which means new likelihoods and retraining.
- Local or household data calibration, and comparing national with local errors (status update).
- Retraining PPO with a reward that values reserve or rationing. Good future work: the shield is a bolt-on fix, and the reward currently gives no value to keeping energy for later.

---

## 5. Deviations from the proposal and status update (disclose in the report)

| # | Proposal / status update said | What we did or plan | Why / how to word it |
|---|---|---|---|
| D1 | Shield "scales down any action that pushes a voltage within a small margin of its limit" (proposal §4) | Implemented exactly that (`ForecastShield`). **1a shows it can't help with the dominant failure.** The revised shield may *command* discharge (rationing/corrective), not just scale down. | Consistent with shielding in Alshiekh et al., where the shield substitutes a safe action. Report the original shield's null result as a finding. |
| D2 | Success = shield "measurably reduces the likelihood of the most likely failure" | Kept. Measured as best log p at equal budget plus time to failure. If no failure is found in the window, report "none found at budget X". | Same criterion; just state how it is measured. |
| D3 | Status update framing: discharging for money leaves too little energy for later | **Partly corrected.** On the found failures PPO lasts *longer* than idle or rule; energy runs out under an extreme surge. | Use the corrected mechanism. `docs/cs238_project_guide.html` also says "economic behaviour removing a safety reserve"; update it if it's shared. |
| D4 | Load noise per bus (proposal §3) | One shared load error | Descoped (Tier 3); limitation. |
| D5 | Solar "sharp drops for passing clouds" (proposal §3) | Synthetic ±1 kicks with persistence; no explicit cloud events. All failures found are load-driven. | Limitation; optional Tier 2 solar-only search. |
| D6 | AST reward: 0 at failure, log p otherwise, −α − βd at the end (proposal eq. 1) | The code includes the failing step's log p, and uses β = 1000 with a fixed α large enough that any failure beats any non-failure | Same ordering of outcomes; state the exact form in Methods. |
| D7 | Controller state = loads, solar, charge, voltages, time (proposal §2) | The 19-number observation also includes current forecast errors, next-step forecasts, price and episode progress | Document in Methods. |
| D8 | Status update: 10/20/30% reserve plus corrective discharge by Nov 27 | Kept as Shield-RK, but 1b/1c add rationing, and reserve-only becomes an ablation | Driven by the 1a evidence. |
| D9 | Status update: 24-hour episodes, local-data comparison | Tier 2 and Tier 3 respectively | Time; the shield result matters more (TA). |
| — | Additions beyond the proposal | National-data calibration, 2019 historical replay, multi-seed design, controller attribution (1b G5) | Strengths; mention briefly. |

---

## 6. Final report checklist

Structure it around the proposal's sections and metrics so graders can map it directly.

1. **Problem and motivation:** shorten the status-update recap.
2. **Two MDPs:**
   - Controller: 19-number observation, 1 continuous action, reward = −cost/1000 − 3000 × severity.
   - Adversary: 9 or 25 discrete disturbances and the exact reward (D6).
3. **Uncertainty models:**
   - Synthetic: ρ, σ, q = 0.1, and the long-run spread of the error.
   - National data: 25-state Markov model, fitted on 2017–18, 2019 held out, with limitations.
4. **Methods:** PPO, MCTS with persistent rollouts, MC baseline, original shield vs revised shield, preventability analysis.
5. **Results:**
   - [ ] Table: MCTS vs MC by policy and budget, both error models.
   - [ ] Table: idle vs rule vs PPO, best log p and failure step (1a + 1b G5).
   - [ ] Table: best log p and failures found with no shield, the original shield, and each revised variant. **The core table.**
   - [ ] Figure: seed-17 trajectory for P, I, O2, K1 and P+K1 (from 1b).
   - [ ] Figure: cost on 362 days with the shielded controllers added.
6. **Discussion:**
   - Corrected mechanism: energy runs out under an extreme surge, and PPO lasts longest.
   - Why scaling down can't help, and why rationing can.
   - Plausibility: a 6.6-standard-deviation error, p ≈ 10⁻¹⁹.
   - The national-data null result.
   - AST finds the most likely failure, not the overall failure rate. Importance sampling is future work.
7. **Limitations:** toy feeder, national errors applied to it, shared load error, fixed wind, reactive power 0, 5 seeds, deviations D4/D5.
8. **AI disclosure:** cover this phase, consistent with the proposal and status update.
9. **Reproducibility:** commit hash, `scripts/reproduce*.sh`, and a v3 script covering 1a–1e.

Housekeeping:
- [ ] Commit new code and results under `results/v3/` so v1 and v2 stay unchanged. Run `scripts/audit_v2.py` to confirm v2 still reproduces.
- [ ] Add a short README (force-add it, or change `.gitignore`).
- [ ] Record the `pytest` result as was done for v1 and v2.

---

## 7. Compute budget (measured in 1a: 5 runs in parallel on this machine)

| Job | Approx. time |
|---|---|
| One 6k-step v2 search, unshielded | ~17 s |
| One 6k-step search, current shield (about 2× power flows) | ~36 s |
| One 30k-step search, current shield | ~3 min |
| Revised shield (up to ~21 forecasts per step, but most steps pass with 1) | 1.5–4× the current shield; measure in 1c |
| 1b in full (replays + two 6k attribution searches) | < 5 min |
| 1d grid: about 3 variants × 5 policies × 5 seeds × (6k + 30k) | ~1–3 h with 5 in parallel |
| PPO retraining (Tier 3 only) | ~110 s per policy |

Compute isn't the bottleneck. Implementation, checking and writing are.

---

## 8. Decisions to make

- [ ] Actual final deadline, and who owns which tier.
- [ ] 1b: report both sequence extensions (E-surge, E-calm) and both targets (0.950, 0.955). Agree before running.
- [ ] 1c: which variant to build, chosen by the 1b decision table.
- [ ] Reserve all day vs only in a high-load window (default: all day).
- [ ] Shield variant and r for the 30k national-data runs (suggest the 1c main variant; r = 0.20 if it's Shield-RK).
- [ ] Whether finer tail bins (1e optional) and the solar-only search (Tier 2) are in scope.

---

## Log

- **2026-12-04 (plan review):**
  - Checked every step against the code and the 1a outputs.
  - Corrections:
    - one full-power step uses 5.6% of charge, not 5%, because of the 90% efficiency
    - search timings are about 17 s / 36 s (measured), not 9 s / 21 s
    - failure mechanism corrected (energy runs out, PPO lasts longest)
  - Added: 1b spec (goals G1–G5, hypothesis, controllers, implementation, done criteria), the deviations table (§5), plausibility arithmetic, the solar-only search (Tier 2), and redesigned 1c around rationing.
- **2026-12-04 (1a):**
  - Created `.venv` (Python 3.12) from `requirements-lock.txt`; 30 tests pass.
  - Replayed five failures with and without the current shield: identical, 0 interventions, battery at 0%.
  - MC/MCTS vs the shielded synthetic policies at 6k: identical to unshielded, and unshielded matches the committed v2 results.
  - Idle and rule fail earlier than PPO on the same sequences.
- **2026-12-04:** Plan created from the proposal, status update and TA feedback. `origin/main` has no commits after 2026-11-16.
