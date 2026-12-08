# QoS recovery update

Admission sequence (`--association=sbs-first`):
1. Rank eligible open SBSs by predicted SINR; RX power and distance break ties.
2. Try full demand at every SBS, then minimum QoS at every SBS.
3. If these fail, temporarily reduce admitted targets to min(minQos,demand),
   solve coupled allocation from zero and retry SBS minimum admission.
4. Commit only when the new user fits and all accepted minima are protected.
   Otherwise restore previous targets and allocation.
5. Macro full demand, then minimum, is the last fallback. Macro minimum can
   also use transactional recovery when necessary.
6. After admissions, offer spare resources as whole-demand upgrades, preserving
   accepted targets. Partial surplus upgrades are not implemented.

Recovery lowers all above-minimum reservations in the trial, rather than finding
an optimal subset to downgrade. Failed trials leave no downgrade. Association is
rebuilt at each snapshot; this is not a persistent handover model.
Only growing targets reuse accepted load lower bounds; reductions solve from zero.
Interference remains an analytical mean-load approximation, not an RB-index scheduler.

## Measurements

Paired10-second Always-on tests, seed12345, identical traffic and topology:

| SBS count | First active | New macro/SBS users | QoS | Full demand |
|---|---:|---:|---:|---:|
| 40 primary | 22 | 0/22 | 100% | 100% |
| 50 sensitivity | 22 | 0/22 | 100% | 100% |

The original sinr control assigned21/22 and18/22 to macro in those first snapshots.

Overload test:40 SBS,150 continuously active UEs,60 RB/cell, demand1--10 Mbps,
minimum1 Mbps, duration20s, warmup30s, meanArrival0.2s, session60s, wakeDelay2s,
seed12345, Always-on.

| Version | QoS user-time | Full-demand user-time | Energy Wh |
|---|---:|---:|---:|
| Previous SBS-first | 37.4333% | 34.2% | 13.173674 |
| QoS recovery | 100% | 33.6% | 13.176608 |

New delivered/requested traffic ratio:44.5166%. QoS100% is not full demand100%.
These are single-seed Always-on checks, not power-saving or learned-policy results.
Configs, exit status, hashes and audits are in validation evidence.

## Verification and boundaries

Controlled C++ tests cover surplus reclamation, recovery before macro fallback,
rollback on unusable signal, full service at light load, ranking, cross-cell target
protection and cold/warm solver consistency. Full QA covers build, C++ and Python,
ASan/UBSan, scale40/50, training and evaluation smoke execution. See qa-manifest.json.

CSV headers, observation/action dimensions, sleep controller, reward and power
coefficients are unchanged. Config metadata identifies model_version5 and the
recovery rule. Primary/sensitivity configs select sbs-first; bare defaults remain sinr.

Insufficient coverage/capacity or greedy association can still leave users unserved.
There is no new hard sleep-action safety gate. Retrain DQN for the changed dynamics.
These checks do not calibrate power assumptions or establish physical LTE accuracy.
