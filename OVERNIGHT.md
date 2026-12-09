# Run the full study overnight

We are ready for a larger **exploratory** study. DQN and ICM are calibrated on
11x11; RND, 15x15 and noisy-condition behavior still need checking. The runner
does those pilots first, preserves failures, and then collects the final matrix
without tuning settings or substituting seeds.

## Start

From the project directory, with the existing project environment installed:

```powershell
.\.venv\Scripts\python.exe -u -m rltv.overnight --output results/overnight --workers 2
```

Or use the [PowerShell launcher](scripts/run_overnight.ps1), which locates the
project environment and working directory automatically:

```powershell
.\scripts\run_overnight.ps1
```

Run one of these commands, not both. Neither installs packages or starts a
scheduled background job. Keep the terminal open, the computer plugged in and
awake. Allow **roughly 4–8 hours**, depending on hardware and noisy-condition
runtime, with several GB of free disk space. Two workers each use one PyTorch
CPU thread; reduce `--workers` to one if memory is constrained.

The original batch subsequently completed all 88 jobs. A separate tiny smoke
batch validated all three methods, all five conditions, target audits, plots
and restart behavior. For the 10-seed 11x11 follow-up and its read-only reuse of
the original results, see the [README](README.md#higher-seed-1111-follow-up).

## What runs

| Phase | Coverage | Training runs | Training steps |
|---|---|---:|---:|
| Controlled probes | Existing ICM + direct-pixel prediction and RND familiarity probes; C/D/E, three probe seeds | Separate auxiliary updates | Not environment-training steps |
| Baseline readiness | Both sizes, all three methods, A, seeds 401/402 | 12 | 1.2 million |
| Bonus readiness | Both sizes, ICM/RND, C/D, seed 401 | 8 | 0.8 million |
| Primary comparison | Both sizes, all three methods, A/C/D, seeds 501/502/503 | 54 | 5.4 million |
| Exploratory controls | Both sizes, all three methods, B/E, seed 501 | 12 | 1.2 million |
| **Total** | **86 training runs plus two probe jobs** | **86** | **8.6 million** |

Settings are fixed before any run: branching 11x11/15x15, maze seed 17, goal
distances 20/28, 100k steps per run, horizon 200, discount 0.95, epsilon decay
over 60k steps, ICM/RND beta 0.01 and the existing pilot network settings.
All methods share the same DQN and exploration settings. Noise condition is
the only environment difference within a size. Probe modules deliberately use
their existing controlled classic-maze setup, independent of policy behavior.

Evaluation is frozen and greedy at step zero and every 10k steps: 20 episodes,
50 at the end. This adds at most 50k evaluation steps per run, up to 4.3 million
across the entire batch, separately from training and probe work.

Each size passes the baseline gate only if DQN A reaches at least 80% final
success on **both** pilot seeds. By default an unready size continues as an
explicitly labeled stress test, so the overnight run remains useful. Add
`--strict-readiness` (or `-StrictReadiness` in PowerShell) to stop before primary
runs if either baseline gate fails. Curiosity methods are allowed to perform
worse than DQN; no setting is automatically changed to make them succeed.

## Restart safely

If the run is interrupted, use the same output directory:

```powershell
.\.venv\Scripts\python.exe -u -m rltv.overnight --output results/overnight --resume --retry-failed --workers 2
```

PowerShell equivalent:

```powershell
.\scripts\run_overnight.ps1 -Resume -RetryFailed
```

Completed runs are validated against the frozen manifest and skipped. With
`--retry-failed`, each failed/incomplete run starts **from scratch** in a new
numbered attempt directory. Old attempts and logs remain intact. This is batch
restart, not exact checkpoint resumption. Without `--retry-failed`, failed
attempts stay failed while other jobs continue.

Do not pass sizes, seeds, steps, smoke or other training settings when resuming;
the existing manifest defines them. You may change worker count or gate policy.
Edited frozen configurations or changed training/probe source code block resume:
use a fresh directory for a revised experiment.

An exclusive `.batch.lock` prevents two runners writing the same batch. Normal
completion or Ctrl+C releases it. After a hard crash, remove that file only after
confirming the original runner and its children are no longer active. Do not
start two batches with the same output directory.

## What to inspect in the morning

Open `results/overnight/analysis/REPORT.md` for completion counts, baseline gates,
condition/method tables and learning plots. The analysis handles the unequal
primary/control seed counts and preserves missing contrasts instead of treating
them as zero. It includes:

- `per_seed.csv`: final success, AUC, discovery thresholds, training goals,
  trigger behavior, coverage and separate training/evaluation time.
- `by_condition.csv`: means and ranges, with completed/expected seed counts.
- `contrasts.csv`: C-minus-D for every method and seed, plus each curiosity
  contrast minus DQN's contrast, separately for both maze sizes.
- `curiosity_windows.csv`: raw/scaled/weighted bonuses, scale and clipping for
  trigger versus non-trigger transitions in the first/last 20% of training.
  A no-trigger window has missing bonus means, not zero.
- `rnd_target_audit.csv`: every completed RND target checked against its exact
  initialization. Nonfinite diagnostics or altered targets invalidate a result.
- `missing.csv`: failed, unstarted or invalid runs; no silent substitutions.
- `learning_11.png` and `learning_15.png`: individual-seed curves, method means,
  seed ranges and normalized learning AUC.
- `behavior_<size>.png` and `intrinsic_<size>.png`: distractor interaction/
  proximity and early/late raw/scaled reward comparisons.

`manifest.json` freezes configurations, actual layouts, source hashes and seeds.
`status.json` updates after jobs finish. Raw output and checkpoints live under
`runs/<job>/attempt_0001/`; each attempt's sibling `.json` records status and its
`.log` contains training progress. Probe graphs and final numeric results are
linked from the report. Earlier attempts never enter aggregates after a retry.

The process exits nonzero for interruption, strict-gate stopping or incomplete/
invalid job coverage, after writing the available analysis. Poor learned task
performance alone is not an execution failure.

Regenerate analysis without training:

```powershell
.\.venv\Scripts\python.exe -m rltv.overnight --output results/overnight --analyze-only
```

## Optional checks and smaller runs

Inspect the full manifest without starting any training:

```powershell
.\.venv\Scripts\python.exe -m rltv.overnight --output results/overnight --prepare-only
# Later, execute that exact prepared plan:
.\.venv\Scripts\python.exe -u -m rltv.overnight --output results/overnight --resume
```

A quick smoke check uses 16 training steps, one evaluation episode, smaller
networks, one pilot/final seed and no probes. It is labeled throughout as a
pipeline test and must not be interpreted as scientific evidence:

```powershell
.\.venv\Scripts\python.exe -m rltv.overnight --output results/my_smoke --smoke --sizes 11
```

For a shorter substantive run, choose `--sizes 11`: 43 training runs, 4.3 million
training steps, plus probes. `--steps` and `--seeds` can alter a new batch, but
shorter budgets or fewer seeds change its scientific scope. Use a fresh output
directory for every different specification. `--skip-probes` is available if
you intentionally want training only.

These are descriptive results from three final training seeds and one geometry
per size, not proof that curiosity must win. Preserve failures and negative
effects. Compare repeated triggering with poorer task learning before claiming
a noisy-TV effect. Keep the raw results when sharing the report; the results
directory is ignored by Git.
