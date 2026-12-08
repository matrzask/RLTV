# First experimental milestone for learnable and unlearnable noise

Deliver a small, reproducible experiment that compares goal learning under learnable and irreducibly random action-triggered visual distractions. By the end, DQN, DQN + ICM, and DQN + RND should run through the same training and evaluation pipeline, with preliminary results that connect task performance, distractor use, and intrinsic rewards.

This milestone implements a simple version of the important experiments in the [project plan](materials/curiosity_noise_project_plan.md). It covers environment construction, the baseline, curiosity modules, a bounded pilot, and an initial comparative analysis. A positive noisy-TV effect is not a completion requirement: a validated negative or mixed result also completes the milestone.

## Implementation status

The [GridWorld](src/rltv/env.py) and [DQN baseline](src/rltv/dqn.py) are implemented,
with all five conditions, correctness tests, scripted rollouts, frozen evaluation,
metrics, and evaluation checkpoints. Two no-noise pilot training seeds pass the
initial baseline gate: each final policy reaches the goal in 12 steps in all 50
greedy evaluation episodes after 25,000 training steps. The [pilot record](experiments/baseline_pilots.md)
includes initial failed settings, intermediate instability, and reproduction commands.
See the [README](README.md) for setup and usage. A subsequent [matched noise pilot](experiments/noise_comparison.md)
runs DQN across all five conditions with two training seeds each: every final
policy achieves optimal 12-step goal-reaching, with no persistent distractor
interactions. [ICM is now implemented and compared](experiments/icm_comparison.md)
under the same ten-run pilot protocol, with controlled predictability probes and
raw/scaled bonus diagnostics. All final ICM policies also achieve optimal goal
paths; mean success-curve areas for C and D are both 0.460, without persistent
distractor seeking. [RND is implemented and compared](experiments/rnd_comparison.md)
under the same ten-run pilot protocol. Every final RND policy also achieves an
optimal goal path, and all ten saved random targets exactly match initialization.
RND's C/D mean success-curve areas are 0.570/0.495, with no late distractor
interactions. The simple three-method comparison is complete (30 matched pilot
runs); the longer final study with at least three primary-condition training
seeds remains outstanding.

## Scope and priorities

The milestone began with research materials and no experiment implementation. Use one fixed maze, compact observations, small neural networks, and one shared DQN implementation. Add experimental complexity only after the basic comparison runs reliably.

The primary question is whether learnable versus random triggered noise changes goal learning and repeated distractor use, and whether that difference exceeds the corresponding difference for DQN without curiosity.

Two mechanisms need separate treatment:

- **Transition predictability:** can the next pattern be predicted from the current observation and action? This directly concerns forward prediction in ICM.
- **Observation familiarity:** does the agent keep seeing previously unseen patterns? This directly concerns RND, whose target is deterministic for each observation even when environment transitions are random.

Unlearnable pixels do not guarantee a persistent ICM bonus: the learned representation may suppress them. Likewise, unpredictable transitions do not guarantee a persistent RND bonus if the possible observations form a small familiar set. These are outcomes to measure.

## Experiment set

Use the original condition identifiers. Add E as a small diagnostic control.

| Condition | Patch behavior | Role | Training seeds per method |
|---|---|---|---|
| A: no noise | Constant neutral patch | Establish task learnability and curiosity behavior without distraction | 3 |
| C: triggered learnable | Interaction advances a fixed cycle of distinct patterns | Primary learnable condition | 3 |
| D: triggered random | Interaction samples a new balanced binary pattern independently | Primary unlearnable condition | 3 |
| E: triggered random library | Interaction samples uniformly, with replacement, from C's pattern library | Separate transition unpredictability from observation diversity | 1 initially |
| B: persistent random | Patch resamples on every environment step, independently of action | Simple version of the original contextual experiment | 1 initially |

Every condition uses all three methods. A/C/D require **27 training runs**; B/E add **6 exploratory runs**, giving **33 milestone runs**, excluding pilots and controlled probes. Keep all primary comparisons at three independent training seeds before expanding the controls.

This deliberately changes the original allocation of 36 runs: B receives one seed initially, and the saved budget contributes to E. B and E support exploratory interpretation only. Adding two seeds per method to B restores the original fully replicated four-condition matrix; adding them to E too produces a five-condition, 45-run study.

## Proposed environment defaults

Freeze these settings after the pilot; all numbers below are starting choices rather than established optimal settings.

| Component | Initial choice |
|---|---|
| Maze | One fixed 9 by 9 grid, including its boundary walls |
| Start and goal | Fixed positions; goal roughly 12–20 shortest-path moves away |
| Distractor | A reachable side branch near the start, off the required goal path |
| Actions | Up, down, left, right, interact; identical in all conditions |
| Valid interaction | Interact while standing on the distractor tile; consumes one step |
| Invalid interaction | No physical or patch change, except B's ordinary per-step patch update |
| Task reward | +1 at the goal, 0 otherwise; no trigger or movement reward |
| Episode ending | Terminate at the goal; truncate at 200 steps |
| Observation | Full-grid binary planes for walls, agent, goal, and distractor, plus an 8 by 8 patch |
| C pattern library | Eight distinct balanced binary patterns in a fixed ordered cycle |
| D pattern distribution | Uniform independent draws from 8 by 8 binary patterns with exactly 32 active pixels |
| E pattern distribution | Independent uniform draws from the same eight patterns as C, including possible repeats |

Use the same flattened observation and small MLP Q-network in every method. All curiosity modules receive the full observation, including the patch. This avoids making image encoders a prerequisite for the first experiment; rendering remains available for checking behavior.

In C/D/E the patch changes only after a valid interaction. Initialize each episode from a shared distribution over C's library and keep that reset convention identical across C/D/E. C's current pattern identifies its phase, so the next pattern requires no hidden interaction counter. Fix the library across training seeds; vary policy initialization and sampling randomness. Treat library choice as a limitation of this first experiment.

Match patch shape, pixel balance, range, update opportunity, and interaction cost. Measure the distribution of changed pixels and approximate visual complexity before training. C and D do not exactly match support size or transition magnitudes; E addresses support size but permits repeated patterns. Document these differences rather than claiming perfect matching.

Keep separate random generators for environment noise, policy exploration, replay sampling, network initialization, and evaluation. Evaluation must not advance training generators or running reward statistics.

## Implementation sequence and acceptance gates

### 1. Build the environment and recording format

Implement the Gymnasium-compatible environment, a renderer, condition configuration, and a scripted rollout. Validate goal reachability with a shortest-path solver and make a short example rollout for each condition.

Focused tests must cover deterministic cycling, balanced random sampling, seed reproducibility, legal and illegal interactions, unchanged physical dynamics across conditions, sparse rewards, and termination versus truncation. Random-condition tests should check reproducibility and distribution properties without requiring every draw to differ.

**Acceptance:** a scripted policy reaches the goal; repeated interactions visibly distinguish C/D/E; every run records configuration, seeds, condition, method, and metric definitions. Define distractor proximity as Manhattan distance at most one before collecting results.

### 2. Establish that DQN can learn the task

Implement replay, a target network, epsilon-greedy exploration, checkpointing, and frozen evaluation. Handle termination and time-limit truncation explicitly in bootstrapping. Start with A and record both training and greedy evaluation behavior.

**Acceptance:** as a practical readiness target, DQN reaches at least 80% greedy success over 50 evaluation episodes on each of two pilot training seeds. With a deterministic fixed maze these episodes may be identical; this checks the learned policies, not 100 independent learning outcomes. Use separate seeds for the final study. If the gate fails, fix the implementation or revise maze difficulty before interpreting curiosity experiments.

### 3. Implement ICM and RND with controlled probes

Use separate curiosity networks so auxiliary losses do not change the Q-network encoder. ICM has a learned encoder, inverse action model, and action-conditioned forward model. RND has a frozen random target and a trainable predictor. Document ICM loss weights and all auxiliary update schedules.

Run a controlled probe with the agent fixed at the distractor and scripted interactions. Give C/D/E the same number of transitions and auxiliary updates, independent of any learned policy. Record curves across three probe seeds. Evaluate on separate sequences without updates; C may revisit the same finite phase transitions because memorizing them is the intended learnable task.

Include a small next-patch predictor trained directly on pixels. It should learn C and retain residual error for D and E. For fair error estimates, use matched current-pattern inputs from C's library and fresh stochastic next-pattern draws in D/E. This verifies the generator's predictability without depending on ICM's representation. Separately test that RND learns a repeatedly presented observation and does not change its target weights. Compare C and E under an identical multiset of training observations when checking RND's sensitivity to ordering.

**Acceptance:** the pixel probe establishes the intended distinction, curiosity calculations match their documented definitions, losses remain finite, and RND targets remain fixed. Record ICM feature variance and inverse-model accuracy to help diagnose suppression or collapse. ICM need not retain high error on D, and RND need not retain high error on E.

### 4. Integrate and complete a bounded pilot

Use training reward `r_ext + beta * scaled_r_int`, with beta zero for DQN. Compute intrinsic rewards before updating the curiosity model on that transition. Store the scaled collection-time reward in replay for both curiosity methods, alongside extrinsic and raw intrinsic rewards. Document stale replay bonuses as a limitation.

Use a documented running scale without mean subtraction, with an epsilon floor and a predeclared clipping rule if needed. Log raw rewards, scaled rewards, scale estimates, and clipping frequency separately. Keep the same normalization algorithm across curiosity methods; allow one chosen beta per method, fixed across conditions. Freeze statistics during evaluation.

Start with 25,000 training steps per pilot and at most two candidate beta values per curiosity method, applied to the same A/C/D pilot conditions and seed. Choose settings for stable losses, a usable reward scale, and task feasibility; do not choose them to maximize the C–D difference. Confirm the selected setup on a second pilot seed. Keep pilot seeds separate from final seeds.

Use 100,000 training steps per final run as the initial planning budget. Measure actual runtime and memory before fixing it. If the cycle has not received enough interactions to become familiar, use the fixed-interaction probe to distinguish insufficient exposure from model failure. Make any budget or configuration revision before final runs and record its rationale.

**Acceptance:** every method completes an end-to-end pilot with finite metrics; a frozen configuration exists for each method; measured compute fits the available resources. Keep a pilot ledger recording every attempted setting and outcome.

### 5. Run the milestone experiment batch

Execute A/C/D first for all three methods and three final training seeds. Execute B/E for all methods with one final seed each. Match seed identifiers where practical without assuming trajectories remain paired.

Evaluate at step zero and every 10,000 training steps using 20 episodes; use 50 episodes at the final checkpoint. Use greedy actions, independent environment randomness, and no policy or curiosity updates. Evaluate each agent in its own condition. Count evaluation steps separately from the training budget.

The initial 33-run budget totals **3.3 million training steps**, plus probes, pilots, and evaluation. Under these evaluation defaults, each run uses 250 evaluation episodes including the initial checkpoint and the enlarged final evaluation, or at most 50,000 additional steps. Runtime estimates must include that overhead and the separate cost of each curiosity method.

**Acceptance:** all required runs finish or have an explicit failure record. Log failures and preserve partial outputs; do not silently substitute favorable seeds. Resume runs only with the full learner, replay, optimizer, RNG, and normalization state, or mark the run as restarted.

### 6. Produce the first comparative analysis

Generate a compact report with:

1. Success versus training steps for A/C/D, showing every seed and aggregate variability.
2. Valid triggers per 100 environment steps and distractor proximity, separating training from evaluation.
3. Raw and scaled intrinsic rewards on trigger versus non-trigger transitions, with counts for each group.
4. Fixed-interaction probe curves for C/D/E, including the direct pixel-prediction check.
5. Final success and success-curve area per training seed, plus an exploratory B/E comparison.

Use success rate as the primary task outcome; binary extrinsic return duplicates it. Report steps to goal only alongside success and label it as conditional on success. Define success-curve area as trapezoidal area divided by the common training horizon.

For each method, report the C–D difference in success-curve area and final success, with positive values meaning better performance under learnable noise. Compare each curiosity method's contrast with DQN's contrast. Define early and late windows as the first and last 20% of training before final runs; use them to examine changes in reward and trigger behavior.

For intrinsic reward trends, also record cumulative valid interactions: equal training time does not imply equal opportunities to learn the cycle. If a window has no triggers, record the trigger reward as missing rather than zero.

Treat the training run as the independent unit. Three seeds support descriptive effects and visible variability; single-seed B/E findings are exploratory. A high bonus alone does not demonstrate distraction: a noisy-TV interpretation needs repeated triggering together with poorer task progress. Report policy rollouts from contrasting outcomes, selected by a documented rule such as median success-curve area.

**Acceptance:** a clean checkout can reproduce a smoke run and regenerate the analysis from raw metrics. The report addresses the original hypotheses, including negative results, representation suppression, insufficient trigger exposure, and observation-diversity confounds where relevant.

## Deliverables and working order

Create an installable Python package with environment, DQN, ICM, RND, training, evaluation, and analysis modules. Supply configuration files, focused correctness tests, a batch runner, reproduction instructions, raw CSV or JSONL metrics, and final checkpoints. Record software versions, hardware, commit identifiers, runtime, and all final settings. Keep large replay snapshots optional unless needed for exact resumption.

Implement in the gate order above. A reasonable planning estimate is 8–12 focused working days plus measured batch runtime: roughly two days for environment and DQN, two to three for curiosity and probes, one to two for integration and pilots, and two to three for runs and analysis. These are effort estimates, not calendar commitments.

If compute is constrained, preserve the three-seed A/C/D comparison first, then the small E diagnostic and B context runs. If even the primary matrix cannot finish, label the output as a pilot and state which cells are missing. Additional mazes, large image encoders, hindsight methods, broad hyperparameter sweeps, and noise-intensity ablations belong after this milestone.

The milestone is complete when the validated pipeline, required experiment coverage, raw evidence, and comparative report are available. It does not depend on demonstrating that one curiosity mechanism wins or that random noise necessarily causes a behavioral trap.
