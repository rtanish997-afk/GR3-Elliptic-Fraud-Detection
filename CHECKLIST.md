# GR3 review checklist

This checklist maps the team’s experiment plan to the evidence. The faculty form asks for an eight-section report and a link to the committed project. Student names and identifiers belong in the private Word report. No account credentials, raw transaction records or row-level predictions are part of this repository.

## Data and temporal controls

- [x] Verify Elliptic source files using the [hashes and counts](study/input_summary.json) and [data audit](results/data_audit.csv). The raw files contain 203,769 nodes and 234,355 edges. Reprocessing reproduced all 10 saved arrays including the ID mapping.
- [x] Use only f2–f22, their directed incoming means and log in-degree. Exclude the time index, address features and supplied neighbour summaries from training. All observed edges connect nodes at the same step.
- [x] Fit graph input transformations on periods 1–28 or 1–34. Reject unknown labels in supervised masks. Verify that perturbing later features leaves fitted parameters unchanged.
- [x] Keep validation 29–34 and test 35–49 disjoint. No later label is used in an earlier refit. The snapshot must be complete before scoring.
- [x] Verify [T-Finance and T-Social](study/static.csv) as static checks on attributes. Neither inspected release supplied usable dates. T-Social is a sample. The static checks retain scores and logs, without individual fitted checkpoints.
- [x] Run an additional [DGraph-Fin source-user evaluation](results/dgraph_scores.csv) through the timestamped TGN release. Repeat from saved trees. The official portal was unreachable. This alternative study evaluates a different target.
- [ ] Confirm real fraud discovery times and reproduce delayed-label updates on another transaction network. The DGraph-Fin release only dates interactions.

## Baselines, updates and evaluation

- [x] Compare four original baselines over three seeds. GCN and mean GraphSAGE implement published model families under GR3 conditions. The original beta-filter model is compact.
- [x] Fit and reload a separate full homogeneous [BWGNN architecture](audit/bwgnn.py) with a [training log](checkpoints/BWGNN_full/training.csv), validation thresholds and test results. The protocol differs from the original paper.
- [x] Cross-check test classes against 750,150 original prediction rows and 50,010 full BWGNN rows. Check unique identifiers, labels, seed coverage and score range. See [replay evidence](results/replay.json).
- [x] Check 495 logged monitoring decisions across 11 XGBoost policies, three seeds and 15 periods. Recompute PSI, KS, validation error limits, observed errors and next-period feature masks. The one combined refit after step 38 dropped zero-based positions 28, 31 and 39. Final-period warnings do not lead to test refits.
- [x] Inspect four-period recent windows, cap historical replay at 1,500 cases and discount by 0.93 per period. Compare unfiltered, equal-weight, no-replay, delayed, shift-only, fixed and every-period alternatives.
- [x] Compute [period-level](results/periods.csv) and [pooled](results/seeds.csv) metrics, average precision and trapezoidal PR-AUC, confusion counts, costs, sample standard deviations and [all ties for minimum F1](results/worst.csv). Compare feature shifts and pooled scores on each side of period 43.
- [x] Compare [fixed XGBoost training](GR3_XGBoost_Training.ipynb) with Kaggle version 3. The six retained cells use the same model settings as version 2. All three final model files match the training export byte for byte. The 50,010 fixed-model decisions agree with the verification export. The public training notebook contains no saved outputs. Its aggregate-only export is checked against all 48 fixed-model score rows.
- [x] Inspect the Kaggle tree-training code and match its three final trees to the downloaded archive. Check all eight executed cells in verification version 1. The 45-run verification notebook reloads checkpoints without fitting. It is separate from the newer local experiments.
- [ ] Reconstruct Kaggle development cutoffs from identical development trees. The initial export did not include those trees. The saved cutoffs reproduce the reported classifications. The auxiliary local models reproduce the error limits only.
- [ ] Recover uniform end-to-end runtime and peak memory for earlier runs. Recorded refit times exclude monitoring. Historical runs cannot support a peak-memory or deployment-speed claim.
- [ ] Demonstrate exact reproduction of published scores on their original protocols, if explicitly required. Shared-protocol adaptations of the architectures provide the comparisons here.

## Review and delivery

- [x] Test all 720 dashboard model, seed and period combinations, including terminal warnings, confusion totals and ties. Inspect the [browser export](dashboard/period38.png). The offline view replaces the need to start a web service.
- [x] Provide [verification commands](README.md), private prediction regeneration, reproducible scripts and tests. Training commands are separate and optional.
- [x] Keep raw data, prediction files, local notebooks with unreviewed outputs, secrets and university identifiers out of Git.
- [x] Confirm public GitHub visibility. Reviewers can open the training and verification notebooks here without access to the private Kaggle sessions.
