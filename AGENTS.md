# EnvPool Agent Guide

This file is for agents adding a new environment family or upstream task family
to EnvPool.

## Goal

Ship a native EnvPool implementation that is:

- C++ at runtime
- fully registered
- documented
- deterministic
- pinned to a specific official oracle/version when one exists
- alignment-tested against the official oracle when one exists
- render-tested when rendering is supported
- accompanied by a [tested heuristic solution](#7-heuristic-solutions) for
  the latest registered version of each task, scenario and action mode
- green in full-platform CI and release packaging

Do not stop at a partial port.
Minimize long-term maintenance cost when choosing the implementation, validation
strategy, and scope. Prefer the simplest sound way to establish correctness.

## Hard Rules

- Keep execution plans local. Do not commit plan documents or include them in
  pull requests.
- Do not add a Python runtime bridge for environment logic.
- Do not import the official Python environment inside C++ implementation code.
- If there is an upstream family with multiple registered IDs, support all of
  them before calling the port complete.
- Match the public EnvPool IDs to the upstream task family shape. If the
  upstream exposes multiple named scenarios / env IDs, register them
  individually instead of collapsing them into one generic task.
- Official Python packages may be used only in tests and doc-generation tooling
  as an oracle.
- Pick the exact upstream oracle/version before implementation and keep tests
  anchored to that target. Do not mix comparison baselines across upstream
  versions in one family.
- Start with the new env family, but expand to other environments or shared
  infrastructure when needed to fix a real correctness problem or make its
  validation reliable. Choose the lowest-maintenance sound solution. Do not
  expand scope merely to achieve bitwise or pixel identity; a red check alone
  does not establish a correctness problem.
- Prefer following the closest already-green in-tree alignment/render harness
  before inventing a new comparison strategy. Reuse proven patterns such as the
  MuJoCo DMC-style oracle and render checks when the family shape matches.
- Prefer reusing existing `third_party/` libraries before adding new ones.
  Do not duplicate SDL-like dependencies just because a new env family needs
  them.
- Prefer fetching official upstream/library source in `third_party/` over
  copying source blobs into the repo. If code must be patched, store the patch
  under `third_party/<family>/`.
- Keep env-specific packaging declarative when possible.
  - prefer `setup.cfg`, Bazel data deps, and filegroups
  - avoid env-specific imperative hooks in `setup.py`
- Do not hide large upstream patch programs inside `envpool/workspace0.bzl`.
  `workspace0.bzl` may wire repository rules, but env-family patch payloads
  should live under `third_party/<family>/`.
- If an upstream registry list or scenario list is needed, generate it from the
  upstream source in tooling or `third_party/` rather than maintaining a copied
  handwritten list in runtime code.
- When extending an existing family with new upstream tasks, treat the new work
  as incomplete until the whole intended upstream task set is wired through the
  existing family harness. Do not stop at one representative env because it was
  enough to prove the plumbing.
- When extending an existing family, follow the already-green setup used by the
  older tasks in that family.
  - keep the same oracle/reset-sync strategy unless there is a documented
    reason not to
  - keep the same deterministic/render validation shape unless the new task
    fundamentally cannot support it
  - keep the same GL/bootstrap strategy before inventing a platform-specific
    workaround
- Establish semantic correctness and numerical accuracy; cross-implementation
  bitwise equality is not a universal requirement.
- Prefer ordinary native math. Do not copy a backend's reduction order, add
  platform-specific arithmetic, or pin test-only CPU/BLAS kernels solely to
  remove harmless last-bit differences.
- The same principle applies to randomness: seed reproducibility does not
  require matching NumPy, JAX, or Torch's PRNG, sampling algorithm, draw order,
  or sampled sequence. Prefer existing native RNG facilities. Do not add or
  retain backend compatibility machinery solely to simplify oracle comparison.
  Preserve the task's sampling distributions, constraints, timing, and any
  intentional temporal correlations; only an explicit public compatibility
  contract justifies requiring a particular random sequence.
- Justify floating-point tolerances from the computation, observed error, and
  task semantics. Keep them documented and sensitive to meaningful errors.
  Prefer a simple common criterion over accumulating backend, task, seed, or
  pixel-specific exceptions for equivalent outputs.
- Investigate discrepancies before changing tolerances. Distinguish benign
  rounding from incorrect state, actions, rewards, or transitions; neither
  "macOS only" nor a passing test after widening epsilon explains a failure.
- Once correctness is established, stop chasing smaller residuals. A last-bit
  difference or an isolated changed pixel is not by itself a defect. Correct
  an overly strict assertion instead of adding implementation complexity to
  satisfy it; zero error and the smallest possible tolerance are not goals.
- Do not use `skipTest` to hide a new-env regression on a supported platform
  when the family already has a known-good render / GL setup. Exhaust the
  existing in-tree strategy first, then document the real blocker if one
  remains.
- Before adding a broader tolerance for a new task family, inspect nearby
  existing envs in the same suite to confirm the issue is truly isolated. A new
  task sitting at `1e-5` while older tasks hold `1e-11` is a root-cause
  investigation signal, not a reason to immediately relax the whole suite.
- Minimize packaged assets for upstream-backed families. If only a subset of
  upstream assets is actually needed at runtime, exclude the rest and verify
  that release packaging still works.

## Implementation Loop

1. Read the existing human docs first:
   - `docs/content/new_env.rst`
   - `docs/content/contributing.rst`
2. Pick the closest in-tree reference implementation.
   - `envpool/dummy/` for skeletons
   - a real env family with similar action/obs/render structure
3. If the family wraps an upstream project, design the `third_party/<family>/`
   layout first.
   - repo rule / archive wiring
   - BUILD glue
   - patch files
   - generated upstream metadata helpers if needed
4. Create the env family folder under `envpool/<family>/`.
5. Add the minimum file set:
   - `BUILD`
   - `__init__.py`
   - `registration.py`
   - C++ headers / sources
   - family tests
6. Implement the native spec first.
   - config
   - observation/state spec
   - action spec
   - reward / termination / truncation
   - info keys
7. Implement native stepping logic in C++.
8. Implement native rendering in C++ if the family supports render.
9. Register every supported env ID and EnvPool alias.
10. Add docs:
   - env doc page under `docs/env/`
   - Keep the first ten families (Atari through MiniGrid) in their existing
     order in `README.md` and the Environment toctree in `docs/index.rst`.
     Order later families by when their first PR merged. Append new families
     to both lists and use the same relative order in documentation galleries.
11. If the env has visual output and render is shipped, update the doc page with
    render results.
    - Keep render images on the doc page, not in README.
    - Prefer EnvPool-vs-official comparison images when the official renderer
      exists, with EnvPool on the left and official on the right.

## Preferred File Pattern

The exact filenames vary by family, but most ports need:

- native env / task implementation
- pybind entrypoint
- registration module
- `third_party/<family>/` repo / patch / metadata glue when upstream-backed
- deterministic test
- coverage / smoke test over all registered IDs
- alignment test
- render test

If the family wraps an upstream project with many task IDs, separate the
shared scene / task / observation logic from registration.

## Test Standards

A new env family is not done until the following are covered.

### 1. Registry Coverage

Verify:

- every intended ID is registered
- aliases resolve correctly
- public observation/action spaces match the intended contract
- upstream scenario / env-ID coverage is generated or checked against upstream
  when practical

If there is an upstream registry, add a test that fails when EnvPool misses an
upstream ID that is supposed to be supported.

### 2. Determinism and Randomization

At minimum:

- same seed
- same action sequence
- same observations
- same rewards
- same terminated / truncated outputs
- equivalent rendered content within a justified renderer-noise budget

Run this for multiple steps, not just reset or one step.
The determinism bar is end-to-end: resetting with the same seed and replaying
the same external action sequence must produce the same rollout, not just the
same initial state.
Keep exact checks for deterministic state and discrete outputs on the same
build and platform. Rendering may contain backend noise even at fixed state;
apply the same visual correctness criteria used for oracle comparison rather
than requiring every pixel to repeat bitwise.
For new tasks added to an existing family, mirror the coverage shape of the old
tasks instead of only testing one new ID.

Also enforce the regression boundary from
[#432](https://github.com/sail-sg/envpool/issues/432): a task that ignores its
seed or freezes its goals can still pass same-seed equality tests.

- Test the default public configuration of every intended task. Do not enable
  a special randomization option just to make a test pass.
- For upstream-stochastic tasks, check different seeds, consecutive resets
  without reseeding, and parallel environment streams. Recreating a pool with
  the same seed must reproduce the whole sequence of resets and rollouts.
- Compare actual observations and semantic state, not IDs, episode counters,
  RNG metadata, or numerical/rendering noise. Group multi-player state by
  environment rather than comparing players within the same match.
- Check independently randomized components separately, such as initial pose,
  goal, layout, terrain, or object properties. Pose noise must not hide a
  frozen goal. Inspect hidden task/model state when observations cannot prove
  that a component changes.
- Preserve behavior that the pinned upstream intentionally keeps fixed. If
  randomness appears only during stepping, use identical external actions
  across seeds and vector slots and check real rollouts for that variation.
- Keep these assertions in the existing family tests, run them on all supported
  platforms, and include public reset checks in installed-wheel validation.
  A manual probe alone is not permanent regression coverage.

### 3. Alignment Test

When an official implementation exists, add oracle-based alignment tests.

Follow the original native-state transfer pattern: the 2022
[HalfCheetah implementation](https://github.com/sail-sg/envpool/blob/8cacab6c5a522704e7539b1a37a57bcf4fd1c888/envpool/mujoco/half_cheetah.h)
uses standard C++ distributions and exports `info:qpos0` / `info:qvel0`;
its test sets the oracle's state and then compares action-driven rollouts.
Test-only hidden-state exports can use the existing `ENVPOOL_TEST` convention.

Default standard:

- expose the minimum semantic hidden state needed through EnvPool's `info`,
  reusing existing fields. Copy that state into the oracle before stepping it
  with the same external actions; prefer this over a compatible PRNG or a
  separate shared-random-input framework
- first check what each copied field means, how the native implementation
  generates it, and whether copying it would bypass the behavior under test
- prefer a reset-time copy when sufficient. Per-step hidden-state copies are
  allowed when their correctness is checked separately. Document the copied
  fields and what the oracle still computes independently; copied components
  are not themselves verified merely because the oracle accepts them
- compare each independently computed transition and its outputs before a
  subsequent state copy can overwrite the result being checked. Distinguish
  synchronized step checks from uninterrupted independent rollouts, and retain
  native multi-step and unsynchronized checks for behavior that copying hides
- exact shapes, dtypes, discrete values, agent IDs, masks, and
  terminated / truncated flags
- numerical agreement for floating-point observations, rewards, state, and
  exposed info, using tight, documented absolute and relative tolerances where
  needed; keep exact comparisons where they are natural and stable
- equivalent rendered scene content within a documented image-error budget
  that catches meaningful visual regressions; exact pixels are optional when
  naturally stable, not a completion requirement
- cover every registered env ID, not just one representative case

Investigate numerical or rendering differences enough to distinguish harmless
variation from changed task behavior, discrete events, or growing state drift.
For images, assess scene content and the extent of the difference, not an
isolated pixel's peak error alone. Use representative full rollouts to justify
the comparison, then stop once it establishes correctness. Do not reverse
engineer every hardware kernel or renderer detail to eliminate benign noise.

Do not relax checks without evidence just to make CI green. Correctness and
necessary validation fixes may span environment families.
Do not skip entire envs or platforms to get CI green.
Do not replace state-sync oracle checks with long-horizon score-only checks.
When a family already has older align tests, the new-task align setup should
look the same unless a documented upstream difference forces a change.
State synchronization can conceal missing native randomization; it does
not replace the separate #432 checks above. Those checks must observe native
resets without synchronizing or overwriting their state.
Check the generation of copied hidden state separately, including relevant
sampling bounds, distributions, independence, and temporal correlations, without
requiring the oracle's exact sample sequence. Extend existing behavioral tests
rather than adding a general replay framework or duplicating the implementation.

### 4. Render Test

If render is supported:

- test reset render
- test multi-step render
- test batched render shape / dtype / env-id selection as applicable
- add doc render comparison images when the family has an official visual
  reference

Do not only test the first frame.
When adding new tasks to an existing renderable family, extend the all-task
render coverage rather than validating only one cherry-picked env.

### 5. Rollout Length

Use nontrivial rollout lengths.

- Do not rely on reset-only checks.
- Do not rely on a single action repeated for a handful of steps.
- Include multiple action patterns and enough total steps to exercise terminal
  logic and state transitions.
- For oracle alignment, prefer running to episode end when feasible. Very short
  rollouts are only acceptable as an early smoke check, not as the final
  alignment bar.
- Heuristic return / score regression checks are useful only as a coarse sanity
  check. They do not establish semantic alignment when a step-level oracle
  comparison is available.

### 6. Multi-Agent / Multi-Player Cases

If the env family supports multiple players:

- test player-shaped actions and observations
- test done / terminated semantics carefully
- check whether official APIs expose per-player values or env-level values
- document any remaining API mismatch as a TODO in code

### 7. Heuristic Solutions

Provide a runnable rule-based policy for the latest registered version of
each task, scenario and action mode (e.g. Ant-v5). Include unversioned
tasks. When adding a newer version, move the example, tuning, score
assertions and video to that version.

For Atari, cover every game with DQN preprocessing on NoFrameskip.
Limit the additional players that act on each raw RGB frame to
[the eight games in the comparison](examples/heuristic/atari.md#does-changing-the-input-help).
When practical, evaluate all opening waits remotely, including zero.
Waits that differ by a multiple of four can look identical at reset
yet change a timing cue later. If one exposes a bug, use it in
the regular regression test. Match the opening buttons and count
resets per slot. The same seed can give different waits across
platforms, even on an earlier reset. If you're grading a flipper
save, check that the ball reaches the flipper. Try the old player
on the same start to confirm it still fails. When matching a
paper's time limit,
[check what the clock reads at reset](examples/heuristic/atari.md#replay-the-same-opening).

Keep per-ID resets and tests for older versions' distinct dynamics,
observations, rewards, end flags and rendering. To check an older version,
you can drive both EnvPool and the oracle with the current policy without
setting a score target for that ID.

Put each distinct policy in a class in `heuristic.py` beside the family's
`registration.py`. Keep task-specific actions, outcomes and metrics in the
family. Reuse [the evaluator](envpool/heuristic.py) for the rollout loop
where applicable. The regular family tests and the
[example](examples/heuristic/) should import the same classes directly.
Tests must not depend on examples. Share control logic across related tasks.
Aliases with identical behavior can share a solution.

Call policies as `policy(obs, step)`. Choose actions using only the public
observation, the episode step, prior observations and actions, and fixed
task rules. Never pass `info` (including action masks from `info`), the
environment, seed, slot ID, oracle or hidden state to a policy. Use `info`
only for routing in the shared evaluator. Keep task-specific measurements
and oracle checks in the family tests.

Derive the strategy from your own games. If you need a map, explore and
draw it yourself. Limit external research to task rules and score references.
If you encounter a solution or a hint, record the source at the time.
In the PR, say what it gave away and which decisions it influenced,
even if you later work them out yourself. Include hints from neighboring
tests. When you replace a player, measure its scores anew.

You can build your own model, for example by measuring how far a player
moves after each action. Check its predictions against observations, rewards
and public outcomes such as lives remaining. Don't use environment source
code, ROM disassembly or internal state, even offline to choose starting
parameters. This includes internal state exposed through `info`, such
as Atari RAM. Its use in simulator alignment tests is covered above.
Trace inherited parameters and templates back to the experiments that
produced them. If a fit used a disallowed input, discard it and redo the
measurement before tuning. For example, you can [calibrate a Doom turn](examples/heuristic/vizdoom.md#how-far-did-i-turn)
by turning until you see the same wall again.

Where feasible, use the same episode for determinism, alignment and scoring.
Run seeds `[a, a, b, c, ...]`, check the two copies of `a` step by step,
and replay its actions in the oracle from a synchronized start. Count each
independent seed once. Include the final reward in the return and check the
episode length, end flags and task outcome before automatic reset. Assert
exact returns when the task rules imply them. Keep pool recreation, seed
variation and render checks. Use additional seeds or short, deliberate
action sequences for branches the policy or a single oracle trajectory misses.
Remove redundant rollouts only after identifying what each covered.
Try grading an obvious mistake on the same start. In
[Enduro](examples/heuristic/atari.md#can-you-score-enduro-from-the-finish-photo)
you can score higher by parking whenever you see the flags and finish
456 km behind. Check the odometer too. See when the board updates.
A pass appears one game frame after you earn it, so count a last-frame pass.
Check what reaches the observation, too. A pooled digit can retain
strokes from the previous score. The [Pitfall II example](examples/heuristic/atari.md#did-i-get-the-last-10000-in-pitfall-ii)
uses a digit seen earlier in the episode to check the winning frame.
Watch for progress even when the reward is zero. Saving only scoring
frames missed [two of seven Earthworld clues](examples/heuristic/atari.md#why-do-seven-earthworld-clues-pay-five-points).
If a counter wraps, report both the unmodified episode return and
actual progress verified on screen (e.g. sections cleared in Entombed).

1. **Set the target.** Aim for the best attainable score under the default
   settings and reset distribution while meeting the task's objectives and
   constraints. Use a proven optimum when available. Otherwise seek the
   strongest credible result from any algorithm under comparable settings,
   including task version, observations, rewards, time limits and opponents.
   If neither is available, derive a measurable goal from the task's rules.
   Beating a weak baseline or passing a CI threshold is insufficient.
2. **Iterate to convergence.** Refine both the rules and their parameters.
   Compare candidates on the same development seeds. When a change fixes a
   failed start, also try it on a start the previous policy handled well.
   Count each comparable full episode once, including ones you played
   while screening candidates. Keep mid-game practice scores separate.
   [Time the shared opening](examples/heuristic/cig2018/README.md#faster-experiments)
   in a speedrun. Sometimes a candidate has already lost before
   it could press a different button.
   Confirm gains across starts. Stop early only if the policy
   demonstrably attains the optimum.
   Otherwise require at least 100 consecutive iterations without a confirmed
   gain for each task and mode. Count each rule revision or search generation
   once. Replaying an unchanged policy does not count. Reset the count
   after each gain. If a meaningful gap remains, investigate failures and
   try a different strategy. Keep the integration open while promising
   changes remain untested. A plateau alone does not prove optimality.
3. **Verify the result.** Freeze the policy and evaluate complete episodes on
   fresh seeds, including failures. Compare with the reference on the same
   starts when possible. In the PR, report the seeds, mean and spread of
   returns, task outcomes, target source and remaining gap. Give the evidence
   of optimality or the number of iterations since the last gain. Run searches
   and large evaluations remotely, outside CI. Say when fresh seeds
   repeat starts or deals you've already seen during tuning.
4. **Test and show each solution.** Run the same policy in the regular family
   tests. Assert both a score threshold and the actual task outcome on a small
   reproducible batch. Base thresholds on measured variation across supported platforms.
   To shorten a score test, look for an earlier success that the previous
   player misses on the same starts. Keep the checks that need a full episode.
   Time the example too. `make release-test2` runs it on every wheel. For a
   long game, the wheel smoke test can use a shorter time limit if the example
   prints it alongside the score. Share a real rollout video for each task
   and action mode with the reviewer. If the task has no renderer, visualize
   the recorded trajectory. Keep videos out of the repository and wheels.

## Validation Commands

Run the narrowest useful checks while developing, then the broader checks
before sending for review.

Common local checks:

```bash
make ruff py-format
make mypy
make cpplint
make clang-format
bazel test --test_output=errors //envpool/<family>/...
git diff --check
```

Broader checks when the family is ready:

```bash
make bazel-test BAZEL_TEST_TARGETS=//envpool:make_test
```

If docs changed, also run the relevant doc validation path.
Before declaring the family done, ensure the corresponding GitHub Actions test
and release jobs are green on all supported platforms.

## Review Bar

Before opening or updating a PR, verify:

- no Python bridge leaked into runtime implementation
- tests cover all registered IDs
- default seed, repeated-reset, and parallel-state variation satisfy #432;
  independent randomized fields are checked without oracle state sync
- docs match actual supported IDs and render results
- any tolerance is justified and scoped
- no backend-specific math emulation or test-only CPU/BLAS pin exists merely
  to force bitwise oracle agreement
- no PRNG, sampling-order, or random-sequence compatibility layer exists merely
  for oracle comparison
- cross-family changes address real correctness or necessary validation issues
  with the lowest-maintenance sound solution; no per-case exceptions exist
  solely to force bitwise or pixel identity
- hidden-state copies use minimal `info` fields, are justified and documented,
  and do not replace the oracle outputs being checked; copied behavior has
  separate correctness coverage
- no score-only "correctness" gate is standing in for step-level alignment
- no large env-specific patch blobs remain in `workspace0.bzl` or ad hoc
  `setup.py` logic
- upstream dependencies and patches live under `third_party/<family>/`
- no env-specific tests are skipped on any supported platform
- any new tasks added to an existing family are covered by deterministic,
  alignment, and render tests in the same style as the preexisting tasks
- any unusually large new-task drift has been compared against older tasks in
  the same suite and explained before tolerances were widened
- unnecessary upstream assets were removed from packaging when safe, and the
  release path was revalidated afterward
- all TODOs describe real remaining API gaps, not incomplete implementation

If a new env family cannot meet these standards yet, it is still in progress.
