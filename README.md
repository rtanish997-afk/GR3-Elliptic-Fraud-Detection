# GR3 | Fraud Detection on Transaction Graphs That Holds Up Over Time

Team 64 · 22AIE213 Machine Learning Capstone

Can a detector keep finding illicit transactions when their patterns change? We compare three schedules for updating XGBoost and test whether removing unstable features, keeping some older examples or weighting recent examples improves detection. This is an empirical study of existing techniques. It does not establish a new algorithm.

**Main finding.** Updating after every period achieved the highest mean F1 (62.14%). Selective updates reduced refits from 42 to 1 across three seeds, at a cost of 10.72 percentage points of pooled F1. Only one seed benefited over the fixed model. The gain did not persist reliably across seeds.

## Review the evidence

- [Offline dashboard](dashboard/GR3_Dashboard.html) — download the HTML, then open it in a browser. Choose a method, seed and period. The chart and CSV buttons work without an account. [Example view](dashboard/period38.png).
- [Results with sample standard deviations](results/comparison.csv), [per-seed scores and cost](results/seeds.csv), [per-period scores and alerts](results/periods.csv), [all tied worst periods](results/worst.csv), [feature stability](results/stability.csv), [early and late windows](results/windows.csv) and [thresholds](results/thresholds.csv).
- [Fixed XGBoost training code](GR3_XGBoost_Training.ipynb) · Six steps based on Kaggle version 3. This public notebook has no embedded outputs. It keeps row-level data in memory and exports only three fitted models, two summary tables and the time plot. All ties for minimum F1 are included.
- Validation cutoffs for seeds [42](checkpoints/XGBoost_42/result.json), [123](checkpoints/XGBoost_123/result.json) and [2026](checkpoints/XGBoost_2026/result.json) · [Scores by period](kaggle/metrics.csv) · [Confusion counts](kaggle/confusion.csv) · [F1 over time](kaggle/timeline.png). The fixed model reached 47.93% mean illicit F1. The best update policy reached 62.14%.
- [Executed verification notebook](GR3_Verify_Executed.ipynb) · [Aggregate Kaggle outputs](kaggle) · The replay reloaded 45 configurations. The 300,060 exported classifications for six main methods matched the local run. Full BWGNN and DGraph-Fin were evaluated separately on the laptop.
- The original [training notebook, version 3](https://www.kaggle.com/code/tanishr997/gr3-elliptic-fraud-detection?scriptVersionId=390552447) and [verification notebook, version 1](https://www.kaggle.com/code/tanishr997/gr3-elliptic-model-verification?scriptVersionId=390140141) are private on Kaggle. Both notebooks are available for review above without a Kaggle account.
- [Audit checklist and caveats](CHECKLIST.md). Older study plots, the original study dashboard, original notebooks and baseline checkpoints remain available for comparison. Use the dashboard linked above for all 48 Elliptic runs.

## Elliptic results

Each cell averages the pooled test metric from seeds 42, 123 and 2026. The final column first takes each seed's minimum F1 over periods with known illicit cases. The mean of those minima is reported. All periods 35–49 qualify. The positive class is illicit.

| Method | Accuracy | Precision | Recall | F1 | AP | PR-AUC | ROC-AUC | Worst F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost / Every period | 94.29% | 54.62% | 72.08% | 62.14% | 75.21% | 75.21% | 93.90% | 3.11% |
| XGBoost / Selective | 92.24% | 43.72% | 62.70% | 51.42% | 60.45% | 60.43% | 88.30% | 1.00% |
| XGBoost / Fixed | 91.35% | 39.40% | 61.25% | 47.93% | 58.15% | 58.13% | 86.96% | 0.00% |
| Full BWGNN architecture (local) | 87.62% | 29.60% | 57.68% | 38.50% | 39.76% | 39.71% | 81.38% | 0.00% |
| GraphSAGE | 75.48% | 15.64% | 62.39% | 24.95% | 22.25% | 22.42% | 76.55% | 0.25% |
| Compact BWGNN | 73.27% | 15.03% | 66.48% | 24.46% | 38.19% | 38.16% | 79.39% | 0.20% |
| GCN | 54.08% | 9.68% | 72.61% | 17.06% | 11.83% | 11.79% | 68.92% | 0.93% |

AP is scikit-learn average precision (recall increments weighted by precision). PR-AUC integrates adjacent precision-recall points with trapezoids. Both use continuous scores. ROC-AUC measures ranking across all positive-negative pairs. A missing denominator is marked unavailable. Small support matters. Period 45 had five illicit cases and period 46 had two.

![F1 over time for XGBoost](kaggle/timeline.png)

## Experimental protocol

[Elliptic dataset and usage terms](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set). Credit Elliptic and Weber et al., *Anti-Money Laundering in Bitcoin*, 2019. The original CSVs, transaction-level predictions and raw node IDs are excluded from the repository.

The graph contains 203,769 transactions and 234,355 directed edges across 49 periods. Unknown labels provide graph context only. We trained on 1–28, chose thresholds on 29–34, refitted on 1–34 and evaluated on 35–49. There are 16,670 labelled test transactions, including 1,083 illicit cases. The dataset authors flag future information in f23–f94 and f131–f166. Models use f2–f22, their 21 incoming-neighbour means and log in-degree. The 187-column intermediate file is sliced to indices 0–20, 93–113 and 186 before modelling. We assume same-snapshot edges are visible. This limits real-time use.

GCN and the degree-two beta-filter variant use symmetric links. GraphSAGE uses directed incoming links. The compact variant is not a full replication of BWGNN. Fixed XGBoost was trained on Kaggle. Graph models and adaptive experiments ran on the local CPU. The 55.4-second Kaggle verification job scored saved models without fitting. It rebuilt inputs from the original CSVs, applied each saved update only after the corresponding period, and checked the rates against historical results. It does not independently rediscover triggers.

The shift-only rule (selective) required both PSI and KS to exceed their validation 90th percentiles. It never fired. The combined rule also responded to observed error exceeding its validation limit. It fired only after period 38 for seed 42. Refit windows consist of four recent periods and up to 1,500 older cases. Weights decay by 0.93 per step. The filter retains at least 22 inputs. Compare combined_no_filter, combined_no_replay, combined_no_weight and combined_delay2. Timings exclude drift computation and may overlap other workloads.


GCN applies normalized symmetric propagation before each linear map. GraphSAGE concatenates self and incoming means. Both use two layers, a 16-unit hidden layer, positive weight 4 and 30 Adam epochs at 0.015. These are adaptations to a shared temporal protocol, without claiming identical paper scores. All graph edges in this release join transactions in the same period. This isolates periods even though the original graph implementation batches several disconnected snapshots. We checked raw input hashes, all split masks, historical scaling, validation thresholds for graph models and all 495 drift log rows.

The compact BWGNN uses a single hidden projection, three degree-two beta filters and a scalar output. The [supplemental implementation](audit/bwgnn.py) uses two input projections, the same three filters, a hidden layer after concatenation and two logits. It follows the homogeneous network in the [authors' code](https://github.com/squareRoot3/Rethinking-Anomaly-Detection/blob/master/BWGNN.py) with a PyTorch sparse implementation, 16 hidden units, 30 epochs, Adam at 0.01, inverse-frequency weighted cross-entropy and our temporal split. Differences also include loss and optimizer settings. This comparison cannot isolate the effect of depth.

The baseline XGBoost used 120 trees, depth 5, learning rate 0.08, row and column subsampling 0.85. Its saved validation cutoffs came from Kaggle. The initial tree export includes only the final trees. The separate local development trees calibrated error limits. They give different validation-optimal classification cutoffs and were never used to change the Kaggle cutoffs. Combined warnings also occurred in period 49 for seeds 123 and 2026. There is no period 50 to score.

## Reproduce without fitting

Use a clean Python 3.12 environment from the repository root. CPU runs were checked locally with Python 3.12.14. Exact dependency versions are in [requirements.txt](requirements.txt). Place the three original Elliptic CSV files directly under `data/raw`. Start from a fresh directory to preserve previous outputs.

~~~sh
python -m pip install -r requirements.txt
python src/preprocess.py
python verify.py data/raw
python audit/rebuild.py data/raw
python audit/bwgnn.py
python audit/score.py
python audit/protocol.py
python -m unittest discover -s tests -v
python dashboard/build.py
~~~

The original verification script checks 720 records (45 runs times 15 periods and one pooled row). The new audit covers 48 runs with 720 period-only rows and another 48 pooled rows. The two counts of 720 describe different tables. The dashboard builder uses the committed aggregate tables. Optional view checks use Node.js with `node tests/dashboard.cjs`.

`audit/rebuild.py` writes the 750,150 original prediction rows to `private_test/preds.csv`. Full BWGNN predictions go into `private_test/full/full_predictions.csv` (50,010 rows). Recomputed summaries go into `private_test/recalculated`. The [replay check](results/replay.json) matched every original classification and all full BWGNN classifications. Tiny score differences can affect ranking ties. The [Kaggle comparison](results/agreement.json) matches 300,060 classifications for the six main methods. To compare a downloaded output, append `--kaggle-zip PATH_TO_KAGGLE_ZIP` to the scoring command. Keep raw datasets, transaction IDs, labels, prediction archives and student details out of Git.

## Optional fresh reproduction

Use a fresh working copy for these training steps. The default restore_baseline.py uses the final XGBoost checkpoints to rebuild a private input archive. To train XGBoost from scratch instead, pass --train to that script in a fresh directory. The local scripts below train the graph models and adaptive policies. GR3_Continuation.ipynb contains the alternative training workflow for a new Kaggle session using the baseline ZIP.

~~~powershell
$env:PYTHONPATH = "$PWD"
python src/preprocess.py
python restore_baseline.py
python study/graph.py
python study/update.py GR3_XGBoost_Results.zip
python study/combined.py
python study/evaluate.py
python study/diagnose.py
python study/plots.py
python study/dashboard.py
~~~


For a fresh full BWGNN fit, run `python audit/bwgnn.py --fit-missing` in a separate checkout without the supplemental weight files. Existing checkpoints always take precedence. Original training scripts may write study tables. Keep the review checkout unchanged.

## Other datasets and scope

- [DGraph-Fin TGN release](https://www.kaggle.com/datasets/chenxi1228/dgraphfin-tgn-style), chenxi1228, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [SPEED conversion](https://github.com/chenxi1228/SPEED/blob/main/DGraphFin2TGN.py) and the [original benchmark](https://github.com/DGraphXinye/DGraphFin_baseline). Download only ml_dgraphfin.csv and run `python audit/dgraph.py PATH_TO_CSV_OR_SINGLE_FILE_ZIP`. Use `--fit-missing` in a separate checkout without saved DGraph checkpoints for a fresh fit.
- [Split](results/dgraph_split.csv) and [scores](results/dgraph_scores.csv). We group by the first timestamp at which each user is a source. The label is the source user's class (0 or 1). Classes 2 and 3 provide graph context only. Features use first-day edge count, distinct targets, and target popularity through the previous day (mean, maximum and fraction previously unseen). Input and target IDs are separately reindexed and never used as features. The experiment assumes historical labels are available by the fitting cutoff. The release has edge timestamps but no dates of fraud confirmation. This is a retrospective user test. It does not validate live updating or transaction classification on a second network.
- DGraph-Fin XGBoost uses 80 trees, depth 4, learning rate 0.08 and 85% row and column sampling. Training uses days 1–492 and validation 493–656. The final model uses 1–656 and is scored on 657–821. Each seed detected just 6 of 337 positives in 66,517 users. Mean accuracy 98.07%, mean F1 0.93%. A high accuracy provides little reassurance here.
- [Static checks](study/static.csv) use [GADBench](https://github.com/squareRoot3/GADBench). The inspected files have feature and label tensors without usable event timestamps. Run `python study/static.py PATH_TO_GADBENCH` in a fresh copy with the original tfinance and tsocial binary files. The parser checks named tensor headers at release-specific offsets. We used all 39,357 T-Finance nodes and 200,000 sampled T-Social nodes with stratified 80/20 splits, ten attributes and threshold 0.5. These results are attribute-only checks. They provide no temporal evidence.

## Model references

- [Weber et al. (2019), Anti-Money Laundering in Bitcoin](https://arxiv.org/abs/1908.02591).
- [Kipf and Welling, Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) and [Hamilton et al., GraphSAGE](https://arxiv.org/abs/1706.02216).
- [Tang et al., BWGNN](https://github.com/squareRoot3/Rethinking-Anomaly-Detection) and [Chen and Guestrin, XGBoost](https://arxiv.org/abs/1603.02754).
