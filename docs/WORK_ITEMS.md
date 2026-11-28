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
