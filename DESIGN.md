# Design

## Purpose

Provide one reproducible analytical environment for scalable sleep-control research, with separate learner and evaluation code. Preserve a reviewable baseline and use one metric contract across controllers.

```mermaid
flowchart LR
  C[Scenario JSON] --> S[NS-3 analytical core]
  S --> T[Traffic and topology]
  S --> R[Association and RB allocation]
  R --> P[Power and wake integration]
  P --> O[Observation and reward]
  O --> G[Gymnasium process bridge]
  G --> D[Double DQN]
  D -->|hold or one toggle| S
  S --> E[CSV evidence]
  E --> A[Independent audit and paired comparison]
```

## Contributions retained

| Submission | Integrated role | Limits |
| --- | --- | --- |
| Omar | Main event-driven environment, seeded topology/traffic streams, process protocol, measurements and logging; split into C++ components | Analytical radio model; new version adds explicit boot state and full-demand metrics |
| Abanoub | Protected service admission, macro fallback and whole-demand upgrade ideas, adapted into `src/admission.cpp` | Small-network reference; protects accepted targets, not a global optimum or guarantee to admit everyone |
| Kirolos | Wake duration, separate boot power/transition energy and repeated-seed reporting | Event integration replaces 15-minute snapshot blending; sample SD is null when only one trial exists |
| Nada | Transition-dataset role, continuity checks and separate offered demand/delivered capacity | One schema now records current measured state and true next decision state; no imported lagged-utilization claim |
| Emm | DQN control/evaluation role, implemented as a documented PyTorch learner | Original agent header was missing. This is a new implementation; no claim to recover that learner. Its uncapped delivery and disconnected LTE scaffolding are not imported |

Original files and SHA-256 records are in `reference/`. Adaptations are implementation choices authorized for this integration, not evidence that the paper specified these settings.

## Components and complexity

`environment.cpp` owns lifecycle and configuration checks. `topology.cpp` owns geometry and channel gains. `traffic.cpp` pre-generates independent UE session events and integrates measurements between changes. `radio.cpp` owns load-coupled rates/allocation; `admission.cpp` is an optional protected-service reference. `control.cpp` applies actions and schedules wake completion. `observations.cpp` defines the schema and `logging.cpp` writes evidence.

Action outputs grow as `M+1`, rather than `2^M`. Compact feature count is `8 + 14(M+1) + 2M`; the learner uses a fixed-width MLP. SINR candidate ranking computes total estimated interference once per user, reducing that ranking pass from O(UM²) to O(UM). The integer allocation fixed point has a finite resource-count bound. These are structural bounds; empirical QA covers 40 and 50 SBSs, not every permitted maximum.

Protected admission repeatedly resolves coupled allocations, so it is capped at 16 SBSs and 32 UEs. It reserves each admitted QoS floor before attempting whole-demand upgrades and retains rejected users in service denominators. Its geometry/traffic must match the other methods before a research comparison.

## Time and transitions

Traffic is independent of policy randomness. Events change service immediately and accumulate the previous snapshot up to the event. A decision completes the preceding transition, advances scheduler rotation and emits the next observation before consuming an action. A selected wake first enters a boot phase with its own power; completion is a scheduled event. Switching joules are charged once in addition to the integrated supply energy. Boot/cooldown state is observable.

The process protocol is `OBS,episode,step,<features>` followed by an integer action and `RESULT,episode,step,reward,done,<next-features>`. The bridge verifies sequence, dimensions, finiteness and equality with the following observation, bounds waits, closes failed processes and requires reset after termination. CSV schema names, action definition and settings accompany each run.

When a boot completes exactly at a decision timestamp, the decision first completes due wakes. The later scheduled callback is idempotent, so it cannot wake a cell that the same decision has already put back to sleep. This avoids an extra control interval of blocked eligibility caused by NS-3 event insertion order.

## Learner and evidence

PyTorch owns online/target networks, replay, terminal bootstrap masks, Huber loss and target synchronization. A single joint reward controls one toggle at each decision. Checkpoints contain a weight dictionary and schema, and load with `weights_only=True`. They are evaluation checkpoints, not optimizer/replay resume snapshots. Evaluation verifies checkpoint hashes and rejects overlapping training seeds.

Comparisons retain both minimum QoS and full-demand service, integrate energy in joules and export Wh, and verify paired offered traffic/topology hashes. Normal and sanitizer tests use independent physical-unit controls and exported-record reconciliation. Original-Omar regression checks compare common metrics under zero boot delay. A software smoke test does not measure convergence, novelty or useful energy/QoS performance.

## Trust boundaries and known limits

The simulator and configured executable are trusted local programs. Arguments use subprocess arrays without a shell. Invalid actions/configurations are rejected. Output roots must be fresh and C++ refuses to truncate an existing dataset. Downloaded NS-3 archives are checksum-verified and safely extracted. The bridge is a local pipe interface, not a network service or isolation sandbox.

Mean RB-overlap interference, instantaneous analytical reassociation, fixed session duration, absent packet queues/control-channel interference, and synthetic traffic remain model limits. Compact observations aggregate hidden per-user state. Boot timing/power are illustrative assumptions. Remote GitHub Actions, alternate hardware and physical LTE trace validation require their own actual execution evidence.

## Change record

2026-10-26: owner selected Omar as the main environment and requested a modular merge of all five recommended roles, full QA, and PR preparation before any upstream push. Branch: `feat/scalable-hetnet-workspace`.
