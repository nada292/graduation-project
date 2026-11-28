# Project implementation agreements

- Preserve `reference/submissions/` and its provenance hashes. Do not silently edit original team code.
- The runnable core is analytical; do not describe its outputs as LTE packet measurements or exact paper reproduction.
- Keep 40 SBSs primary and 50 a separately labeled sensitivity case. New values are explicit reconstruction choices.
- Keep C++ simulation, Python learner, experiment configuration and QA separate. Actions are hold or one SBS toggle; never enumerate `2^M` joint actions.
- Every delivered run needs its configuration, seeds, code/binary hashes, outputs and status. Use fresh output directories and retain failed cases.
- Run `python tools/qa.py --ns3-root <configured-tree> --output <fresh-directory>` before a proposed push. Do not mark unexecuted remote CI as passing.
- Record work in `docs/WORK_ITEMS.md`; completion of software delivery does not complete personal-understanding or physical-validation milestones.
- Keep comments concise and explain only non-obvious assumptions, constraints and reasoning.
- Work on a feature branch. Do not push to upstream/main or merge a PR without the owner's instruction.
