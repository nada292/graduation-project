# QoS recovery work item

Request: retain SBS-first SINR ranking; reclaim old users' above-minimum resources
under overload, keep all accepted minima protected, and use macro last.

Implemented transactional minimum-target reductions, cold-start load solving after
reductions, SBS retry before macro, rollback on failure and whole-demand upgrades
after admission. Per-cell RB budgets and all accepted targets are checked.
Config metadata identifies model_version5. Original submissions/provenance preserved.

Controlled C++ and Python integration tests plus tools/qa.py were run. Paired40/50
SBS tests and150-active-user overload evidence accompany this update. Overload
QoS user-time improved from37.4333% to100% in the stated single-seed Always-on test.
See VALIDATION.md and validation manifests for scope and limitations.

No upstream push/merge, sleep guard, reward change, power calibration, CSV-header
or observation-shape redesign. Software QA does not prove universal feasibility
or a useful learned policy; DQN requires retraining after this dynamics change.

## 2026-12-03: isolated runtime optimization

The 24-hour native run was impractically slow. This separate working copy hoists
fixed transmit-power conversions out of link loops, evaluates distances only for
actual ranking ties, delays full-user rollback copies until the capacity precheck
passes, and reuses optimistic rates of unaffected users until a committed load
change. Caching is invalidated after admission and transactional recovery/rollback.

The traffic process, timing, physical coefficients, association priorities, reward,
action space and CSV schemas are retained. No fast-math flags are used. The supplied
original workspace and completed day24 dataset are unchanged.

Controlled C++ tests passed. Five short scenarios compared reference and optimized
binaries on identical inputs; all 75 CSV files matched byte-for-byte and passed the
existing exported-record audit. Peak 40/50-SBS cases ran about five times faster.
These timings are local short-run measurements, not a measured 24-hour runtime.
The supplied full ns-3.47 QA and sanitizer gates have not been rerun for this change.
See the neighboring benchmark-v1.json and benchmark-v2.json for exact scope.

A five-episode small bridge/training smoke test completed: 40 transitions, nine
gradient updates, changed weights, and five independently audited episode exports.
This confirms training execution only, not a useful policy or full-day training.

Additional original-day validation: replayed 97 recorded snapshots from the completed
24-hour Always-on run (14,550 UE records and 3,977 BS records). Associations, requested
and allocated RBs, SINR, capacity, delivery, QoS, per-BS power and utilization matched
with exact double equality. Independently ran the first physical 900-second interval;
all 26 metrics fields matched the original day's first row exactly, including event
integrals. That optimized check took 27.88 seconds locally. Full-day event replay has
not been rerun. See golden-check.log and quarter-hour-result.json alongside this copy.

Full-day follow-up completed: the optimized binary replayed all 86,400 measured
seconds at 900-second decisions with the original seed, traffic, topology and
Always-on configuration. All 15 CSV files and the configuration file matched
the original completed native run byte-for-byte. The 96-transition record audit
passed. Native runtime was approximately 60 minutes (last progress sample 3587 s).
The initial postprocessing attempt used the auditor's hard-coded hetnet prefix;
an audit-only alias folder corrected that mismatch without replaying or changing
native output. Evidence is in full-day-check/validation.json. This validates this
complete controlled run; it is not a power-saving or full-training experiment.

## Training wait and episode-boundary recovery

Changed the Python bridge/trainer/evaluator reply timeout to a configurable 600 s
default. Added immutable per-episode generations with full learner, optimizer,
replay, target network, RNG, exploration counter, initial weights and histories.
The trainer supports --resume with a total episode target. Configuration, code,
binary and PyTorch compatibility checks precede continuation; failed attempts
remain separate. OS locks prevent concurrent writers and release on process death.

Python checks: 57 tests passed, including a delayed reply beyond the old 30 s
limit; uninterrupted vs staged training; mid-episode interruption; recovery after
generation commit but interrupted alias publication; corruption detection; and
writer locking. Learned state, losses and rewards matched exactly after resume.
Two existing Gym observation-bound warnings remain. Native C++/physics was not
changed for this work. Full ns-3.47 QA/sanitizers and 20 full-day training episodes
were not run. Evidence is under output/training-safety-dec04 outside this copy.

## Paper alignment audit (2026-12-06)

Read-only follow-up identified a 2370 W active idle floor versus the paper's
1500 W Always On table, unspecified paper supply-power/traffic parameters,
and single-SBS toggles per 900-second decision versus the paper's vector action.
Recorded evidence and a separate validation/test design in
output/paper-review-dec06/audit.md outside this workspace. No simulator,
installed trainer, saved policy or data were changed; no new runs started.
Earlier unexecuted-training notes above describe their historical stage.
The later held-out completion mirror reports 12/12 passed for fixed checkpoint
18 on four unseen seeds. These remain analytical reconstruction results.

## kirolos branch delivery (2026-12-09)

Added an isolated hetnet-training directory to the existing kirolos branch;
original root submissions are unchanged. Includes fast standalone C++ source,
modular simulator, resumable learner, 24-hour training config, execution guide
and measured four-step timing. CMake defaults now match installed ns-3.43/default
libraries; tag/profile remain configurable. Physics and saved training runs
were not changed. Models, datasets, binaries and backup archives are excluded.

Complete tools/qa.py passed with PYTHONPATH=python and the configured ns-3.43
tree: lint/format, native build/core tests, 57 Python tests, sanitizer build/core
and 57 sanitizer Python tests, 40/50-SBS comparisons, short training and frozen
evaluation CLIs, and original-submission hash verification. Two existing Gym
infinite-observation-bound warnings remain. See evidence/qa-manifest.json.
Earlier QA attempts retained locally failed first on an omitted diagnostic
script's lint and then missing PYTHONPATH; no failed attempt is labeled passed.
