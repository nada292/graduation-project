# HetNet sleep-control research workspace

A modular analytical NS-3 environment and Python Double DQN for Team 5's energy-aware small-cell sleep-control project. It merges the useful parts of five team submissions while preserving their originals and authorship.

The environment models traffic, mean-load radio interference, resource allocation, supply power and sleep/wake decisions. It is **not an LTE packet simulator or an exact reproduction of the assigned paper**. Training smoke tests establish software execution, not a useful learned policy.

## Start here

- [Design and interfaces](DESIGN.md)
- [Model assumptions and units](docs/ASSUMPTIONS.md)
- [QA scope and execution record](docs/QA.md)
- [Task source and acceptance gates](docs/WORK_ITEMS.md)
- [Contribution provenance](reference/provenance.json)

## Setup

Use Linux, or Windows with Ubuntu WSL. Native prerequisites are Python 3.11–3.14, a C++23 compiler, CMake 3.20+ and Ninja. The tested local combination is Python 3.14, GCC 15.2 and NS-3.47. Python runs on either Windows or Linux; Windows launches the C++ executable through WSL.

Create a Python environment and install CPU dependencies:

```sh
python -m venv .venv
# Linux: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[qa]'
python tools/bootstrap_ns3.py
python tools/build.py --ns3-root .tools/ns3/ns-3.47
```

The bootstrap verifies the pinned archive SHA-256 before extracting it. If a configured NS-3.47 tree already exists, pass its path directly to `tools/build.py`; bootstrap is unnecessary. It enables only core/network/mobility and their dependencies. No custom DQN header is needed.

## Run experiments

### SBS-first association update

`configs/primary.json` (40 SBSs) and `configs/sensitivity-50.json` now explicitly
select `association: "sbs-first"`. Native defaults and the original `sinr`, `rx`
and small-network `admission` modes remain available as comparison controls.

For each user, open SBSs above the RX threshold are ranked by predicted SINR
under already-admitted loads, then received power and distance. All SBSs are
tried for full demand before any SBS is tried for minimum QoS. Only after both
searches fail, above-minimum reservations are reduced transactionally and SBS
minimum admission is retried. Macro full/minimum service is the last fallback;
macro minimum admission can also reclaim above-minimum reservations. Every trial
re-solves allocation/interference and protects all admitted minimum targets.
Ranking is an estimate; trial feasibility uses the resulting loads.

This is greedy admission, not a global allocation optimum. Rejected users remain
in service denominators. Recovery commits reduced targets only when the new user
can be admitted; otherwise it restores the earlier targets and allocations.
After admissions, spare resources are offered as whole-demand upgrades while
protecting all accepted targets. This is not proportional surplus sharing.
Insufficient physical capacity or greedy association can still leave users unserved.
Every reassociation snapshot is rebuilt, so this is not a handover model or a
guarantee that targets persist unchanged across traffic events. Sleep/wake control,
reward, action IDs, observation dimensions and CSV headers are unchanged.
Changing association changes environment dynamics: retrain the DQN even though
old checkpoints have the same feature dimensions. Protected admission can be
more expensive than `sinr`; benchmark long or high-load runs before training.

For a short, manual Always-on check after building:

```sh
mkdir -p runs/manual-sbs-first-01
./build/native/hetnet --sbs=40 --ues=150 --episodes=1 --duration=10 --dt=1 --warmup=30 --seed=12345 --initialMode=on --association=sbs-first --policy=always-on --prefix=runs/manual-sbs-first-01/hetnet
```

Each output path must be fresh. Raw datasets are retained; the audit rejects inconsistent records rather than silently cleaning them.

```sh
# 40 SBSs, three paired seeds, four baseline policies, bounded parallel workers
python -m hetnet.compare --config configs/primary.json --output runs/baselines-40

# Separate 50-SBS sensitivity case
python -m hetnet.compare --config configs/sensitivity-50.json --output runs/baselines-50

# Small training smoke run; five episodes cross the default replay warmup
python -m hetnet.train --config configs/smoke.json --episodes 5 --output runs/smoke-training

# Frozen evaluation rejects training/evaluation seed overlap
python -m hetnet.evaluate --config configs/smoke-test.json --checkpoint runs/smoke-training/policy.pt --seeds 54321 54322 --output runs/smoke-evaluation
```

Installed console commands are `hetnet-compare`, `hetnet-train` and `hetnet-evaluate`. The simulator's `--PrintHelp` lists its native options. The protected-admission reference is selected with `association: "admission"` and is deliberately limited to 16 SBSs/32 UEs; use `sinr` or `rx` for the primary scale.

## Python interface

```python
from hetnet.config import Scenario
from hetnet.env import HetNetEnv

with HetNetEnv("build/native/hetnet", Scenario(sbs=40)) as env:
    observation, info = env.reset(seed=12345)
    observation, reward, terminated, truncated, info = env.step(0)
```

Action `0` holds the configuration; `1..M` toggles the corresponding SBS. A booting cell cannot serve, interfere or be toggled again. The always-on macro cannot be switched off. The finite horizon is included in observations and ends with `terminated=True`; external process failures raise an error. Compact observations are partial aggregates, not a claim of complete Markov state.

## Quality gate

### Long-step training and resume

The simulator reply timeout defaults to 600 real seconds and can be changed with
`--timeout`. It limits each awaited reply; it does not alter simulated time.
Training saves a complete checkpoint after every finished episode, including the
online/target networks, optimizer, replay, random states and exploration counter.
`policy.pt` and `training.json` at the run root remain convenient evaluation exports.

```sh
python -m hetnet.train --binary build/native/hetnet --config configs/primary.json --output runs/training --episodes 1 --timeout 600
python -m hetnet.train --binary build/native/hetnet --config configs/primary.json --output runs/training --episodes 20 --timeout 600 --resume
```

When resuming, `--episodes 20` means finish 20 episodes in total, not 20 additional
ones. The scenario, training code, simulator binary and PyTorch version must match
the checkpoint; timeout may be adjusted. A partially completed episode is rerun
from its original seed in a separate attempt directory. Completed checkpoints and
failed/partial outputs are retained. Complete generations are published by rename;
resume can recover a committed generation even if convenience-export publication
was interrupted. Legacy weight-only checkpoints cannot restore optimizer/replay.
This is episode-boundary recovery, not a guarantee against disk or hardware failure.

```sh
python tools/qa.py --ns3-root .tools/ns3/ns-3.47 --output qa-output/local
```

This builds normal and sanitizer variants; runs C++ tests, Gymnasium/Python integration and regression tests; checks formatting; executes paired 40/50-SBS smoke comparisons; and runs training plus frozen evaluation. It preserves commands, versions, hashes, logs and JUnit XML in the output directory. GitHub Actions runs the same gate on proposed changes. Remote CI is not considered passed until it actually runs.

## Where work belongs

| Directory | Responsibility |
| --- | --- |
| `src/`, `include/hetnet/` | C++ simulation components |
| `python/hetnet/` | Gymnasium bridge, learner, evaluation, comparisons and output audit |
| `configs/` | Explicit scenario choices; 40 primary, 50 sensitivity |
| `tests/` | Independent numerical controls and lifecycle/regression tests |
| `tools/` | Portable setup, build and QA entry points |
| `reference/submissions/` | Unmodified author-attributed source snapshots |
| `runs/`, `qa-output/` | Local generated evidence, excluded from Git |

Use a feature branch and inspect QA evidence before proposing an upstream PR. Original submissions are evidence, not additional production entry points. No license is assigned to team contributions by this scaffold; the team must settle redistribution terms before a public release. NS-3 remains separately distributed under its own license.
