# Budgeted MDP planning for LLM-based test generation

Research code for choosing the next test generation step under a budget. A test session is modeled
as a budget-constrained, finite-horizon MDP: at each step a planner picks one of eight actions
(boundary tests, property fuzzing, LLM instruction synthesis, LLM assertion synthesis, oracle
refinement, counterexample expansion, repair-context retesting, stop). An action mask removes
actions whose preconditions are missing or that the remaining budget cannot pay for, and every step
is logged with its reward components and cost. LLM responses are cached so that runs can be replayed
without provider credentials.

## Contents

- `testgenrl/`: MDP, action, planner, reward, and logging code.
- `scripts/`: dataset construction, experiment, held-out evaluation, and aggregation scripts.
- `tests/`: regression tests (see **Tests**).
- `configs/`: budget and horizon configuration files.
- `data/`: subject manifests and local benchmark inputs.
- `models/full_dataset/`: trained planner model metadata (JSON).
- `results/full_dataset/`: replay-only event logs from the large-scale replay corpus.
- `dqn_eval/`: held-out evaluation (subjects, trained Double-DQN models, per-profile result logs,
  and aggregated tables in `paper_tables_*`).
- `paper_tables/full_dataset/`: derived CSV and LaTeX tables from the replay corpus.
- `pyproject.toml`, `package.json`: environment metadata.
- `docs/project-README.md`: development README snapshot.

## Tests

From the repository root:

```bash
python3 -m pytest tests -q
# -> 37 passed
```

## Reproduction

### Replay and audit (no credentials)

The held-out results (test split, conservative Double-DQN, 3 seeds) are reproduced from the replay
caches and logs under `dqn_eval/`. To re-aggregate the large-scale replay corpus into CSV and LaTeX
tables:

```bash
python3 scripts/aggregate_exp.py \
  --results results/full_dataset \
  --out paper_tables/full_dataset \
  --figures paper_tables/full_dataset/figures
```

Summary statistics are recomputed from the same `dqn_eval/` logs:

```bash
python3 scripts/review_numbers.py            # defaults to dqn_eval/
```

It prints the LinUCB rows (failure-found rate, coverage, return, and boundary/fuzz/LLM action
shares per profile), the failure-found counts with 95% Wilson intervals, exact McNemar p-values of
each Double-DQN seed against Greedy, the fixed schedule and the bandit (per profile, and pooled over
stress and action-balanced against Greedy), and the CQL-weight table for weights 0, 0.3, 0.5, 1.0
and 3.0. `tests/test_review.py` checks the Wilson and McNemar helpers and the LinUCB planner.

### Live rerun (requires provider credentials)

A full live rerun rebuilds provider caches and retrains and evaluates each provider, budget and
horizon cell. It needs LLM provider credentials and cannot run from this repository alone, because
the live `.llm_cache/` directories are omitted (see **Omitted Live Caches**). The held-out
evaluation scripts (`scripts/dqn_eval_run.sh`, `dqn_eval_profiles.sh`, `dqn_eval_rq3.sh`) read a
`GEMINI_API_KEY`/`OPENAI_API_KEY` and populate a local cache on first run.

## LinUCB Baseline

The `linucb` planner (`LinUCBPlanner` in `testgenrl/planners.py`) is disjoint LinUCB (Li et al.,
2010): a ridge regression per action on the 24-dimensional state plus a bias, scored as the
predicted reward plus an exploration bonus `alpha * sqrt(x^T A^-1 x)` with `alpha = 1.0`. `A^-1` is
updated with Sherman-Morrison rank-1 steps, so it needs no linear-algebra dependency. STOP is never
explored and keeps a fixed score of 0. Its logs are under `dqn_eval/results/linucb/`,
`dqn_eval/results_stress/linucb/` and `dqn_eval/results_action_balanced/linucb/`, and replaying it
needs no credentials, for example on the stress profile:

```bash
python3 -m testgenrl.cli run --planner linucb --subjects dqn_eval/subjects_stress \
  --budget dqn_eval/configs/budget.yaml --llm-provider gemini --llm-model gemini-2.5-flash-lite \
  --cache-mode replay --cache-dir dqn_eval/.llm_cache --out <out_dir>
```

## Learned Planner: Masked Double-DQN (conservative, offline)

The `dqn` planner is a trained, state-conditioned masked Double-DQN (`testgenrl/dqn.py`):
an MLP `24->64->64->8` with a separate target network, masked Double-DQN target
(`y = r + (1-done)*gamma*Q_target(s', argmax_{valid} Q_online(s'))`), and experience replay over
the logged transitions. Inference is dependency-light (weights serialize to JSON).

Training is offline: the planner learns from logged baseline trajectories. By default it adds a
Conservative Q-Learning (CQL) penalty (`--cql-alpha 0.5`) that lowers the value of actions that are
rare in the buffer. `--cql-alpha 0` gives the non-conservative learner.

```bash
# train (conservative offline Double-DQN is the default)
python3 -m testgenrl.cli train --runs <runs_dir> --out models/dqn.json
# ablations:  --cql-alpha 0  (no CQL penalty)   --cql-alpha 1.0 (stronger penalty)
```

## Omitted Live Caches

Live provider cache directories under `runs/full_dataset/**/.llm_cache/` are not included: they are
large and can contain live-provider artifacts. This repository supports replay and audit from the
included event logs (`results/full_dataset/`, `dqn_eval/`).
