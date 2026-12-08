# The code used for the 20 training episodes

This is an analytical ns-3 simulation plus online Double DQN. It is not packet-level LTE and does not reproduce the paper's 60% savings. The existing root-level team files are preserved.

Local experiment environment: Ubuntu WSL, ns-3.43 (default library profile), Python 3.13, CPU PyTorch 2.10.0, NumPy 2.3.5, Gymnasium 1.0.0. The historical README describes the original ns-3.47 setup; the instructions here describe this delivery. For a 3.47 optimized build, pass `-DNS3_LIB_TAG=ns3.47 -DNS3_LIB_PROFILE=optimized` directly to CMake.

## Build and install

From this directory on Ubuntu, using your configured ns-3 installation:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[qa]'
python tools/build.py --ns3-root "$HOME/ns-allinone-3.43/ns-3.43"
export PYTHONPATH="$PWD/python"
```

`hetnet-fast.cc` is the standalone amalgamated simulator source used to build the local fast executable. The `src/` and `include/` files provide its modular implementation. Runtime optimizations preserve the supplied scientific model; they do not change supply-power parameters to target a savings percentage.

## Train (new output folder)

```sh
python -m hetnet.train --binary build/native/hetnet --config configs/train-24h.json --output runs/train-20 --episodes 20 --timeout 600
```

Each episode represents 24 hours, with one hold/one-SBS-toggle decision every 900 seconds: 96 transitions/day, 1920 over 20 episodes. Training is online; CSVs are logs of interaction, not a pre-generated offline training dataset. Every complete episode saves CSVs and an immutable resumable checkpoint. Do not run a duplicate writer on the same output.

After closing the terminal or interrupting training, resume the same target count:

```sh
python -m hetnet.train --binary build/native/hetnet --config configs/train-24h.json --output runs/train-20 --episodes 20 --timeout 600 --resume
```

The target is 20 total, not 20 additional episodes. An incomplete episode restarts from the last complete boundary. Binary, code and scenario must match the checkpoint for resume. Newly compiled binaries are not claimed compatible with checkpoints from the old installed binary.

## Completed experiment and measurement

The local experiment completed 20 training episodes. The preselected checkpoint after episode 18 was evaluated without learning on four new seeds (54321–54324), paired with Always-on and threshold. Mean daily energy was 56.9003 kWh (Always-on), 53.5649 (threshold), 55.9689 (DQN). Delivered/offered traffic was 95.6321%, 95.5271%, 94.6863%, respectively. Training completion is not evidence that DQN outperforms threshold.

`evidence/timing.json` records an isolated four-step timing measurement using a learner copied from checkpoint 18 with populated replay: 191.47 seconds in environment reset/steps and 0.0495 seconds in four gradient updates. Environment time includes simulation, logging and bridge overhead. It is not a CPU breakdown or a full-day extrapolation. Original checkpoints were unchanged.

Saved policies, large CSV datasets, Python environments, native binaries and disk/Ubuntu backup archives are excluded from this delivery. Paths in evidence identify the original measurement environment.
