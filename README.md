# GR3 | Fraud Detection on Transaction Graphs That Holds Up Over Time

Team 64, 22AIE213 Machine Learning Capstone

Can selective updating catch more illicit transactions as patterns change, while using fewer refits than updating after every period? On Elliptic, the combined trigger made one refit across three seeds. Updating after every period made 42 refits and produced the highest average illicit F1. The selective gain appeared in just one seed.

## Start here

- Open [the executed Kaggle notebook](GR3_Verify_Executed.ipynb) to review the code and outputs without starting training.
- Download and open [the offline dashboard](study/GR3_Dashboard.html) in a browser to compare the six main runs, switch seeds and export per-period results.
- Inspect [Kaggle metrics](kaggle/comparison.csv), [confusion counts](kaggle/confusion.csv), [update history](kaggle/updates.csv), [all 720 rows](kaggle/metrics.csv) and [sensitivity experiments](study/ablation_results.csv).
- The [original XGBoost notebook](https://www.kaggle.com/code/tanishr997/gr3-elliptic-fraud-detection) and [saved verification version](https://www.kaggle.com/code/tanishr997/gr3-elliptic-model-verification?scriptVersionId=390140141) require Kaggle access. The repository includes the verification outputs directly.

## Test results

Each row averages three pooled test scores across seeds 42, 123 and 2026. Precision, recall, F1 and average precision refer to illicit transactions. Period 0 in exported metrics means all test periods combined.

| Model or update rule | Accuracy | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|---:|
| GCN | 54.08% | 9.68% | 72.61% | 17.06% | 11.83% |
| GraphSAGE | 75.48% | 15.64% | 62.39% | 24.95% | 22.25% |
| Compact BWGNN variant | 73.27% | 15.03% | 66.48% | 24.46% | 38.19% |
| Fixed XGBoost | 91.35% | 39.40% | 61.25% | 47.93% | 58.15% |
| XGBoost, shift or error | 92.24% | 43.72% | 62.70% | 51.42% | 60.45% |
| XGBoost, every period | 94.29% | 54.62% | 72.08% | 62.14% | 75.21% |

![Average illicit F1 by test period](kaggle/timeline.png)

## Experimental protocol

[Elliptic dataset and usage terms](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set). Credit Elliptic and Weber et al., *Anti-Money Laundering in Bitcoin*, 2019. The original CSVs, transaction-level predictions and raw node IDs are excluded from the repository.

The graph contains 203,769 transactions and 234,355 directed edges across 49 periods. Unknown labels provide graph context only. We trained on 1–28, chose thresholds on 29–34, refitted on 1–34 and evaluated on 35–49. There are 16,670 labelled test transactions, including 1,083 illicit cases. The dataset authors flag future information in f23–f94 and f131–f166. Models use f2–f22, their 21 incoming-neighbour means and log in-degree. The 187-column intermediate file is sliced to indices 0–20, 93–113 and 186 before modelling. We assume same-snapshot edges are visible. This limits real-time use.

GCN and the degree-two beta-filter variant use symmetric links. GraphSAGE uses directed incoming links. The compact variant is not a full replication of BWGNN. Fixed XGBoost was trained on Kaggle. Graph models and adaptive experiments ran on the local CPU. The 55.4-second Kaggle verification job scored saved models without fitting. It rebuilt inputs from the original CSVs, applied each saved update only after the corresponding period, and checked the rates against historical results. It does not independently rediscover triggers.

The shift-only rule (selective) required both PSI and KS to exceed their validation 90th percentiles. It never fired. The combined rule also responded to observed error exceeding its validation limit. It fired only after period 38 for seed 42. Refit windows consist of four recent periods and up to 1,500 older cases. Weights decay by 0.93 per step. The filter retains at least 22 inputs. Compare combined_no_filter, combined_no_replay, combined_no_weight and combined_delay2. Timings exclude drift computation and may overlap other workloads.

## Verify without retraining

Use Python 3.12 and install requirements.txt in a clean environment. Extract the three original Elliptic CSV files into data/raw. From the project root run the following.

~~~powershell
python verify.py data/raw
~~~

This packs the saved checkpoints, executes the Python cells of GR3_Verify.ipynb, writes private_test/GR3_verified_results.zip and checks the 720 metric rows. To use Kaggle, run python pack.py, attach GR3_parameters.npz privately along with Elliptic and import GR3_Verify.ipynb. The parameters contain model weights, thresholds, update feature masks and reference rates. Keep the generated prediction ZIP private.

The Kaggle and local versions agreed on all 300,060 exported classifications and on accuracy, precision, recall and F1 in all 720 rows. AP and ROC AUC differed by less than 0.000006. See [measured differences](kaggle/max_difference.csv). Rounding of incoming means is reproduced separately for the original tree and local refits. Run python check_kaggle.py PATH_TO_OUTPUT_ZIP to recheck a downloaded Kaggle archive and refresh aggregate tables.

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

## Scope and limitations

The [static checks](study/static.csv) use only ten attributes and a stratified 80/20 split. Run python study/static.py PATH_TO_GADBENCH with the original tfinance and tsocial files from [GADBench](https://github.com/squareRoot3/GADBench). The reader validates the named tensor headers at offsets specific to those releases. T-Finance uses all 39,357 nodes. T-Social uses a fixed sample of 200,000 nodes. These are static checks only. The [DGraph-Fin authors](https://github.com/DGraphXinye/DGraphFin_baseline) require a separate download from their portal. The portal was unavailable and no second temporal result is claimed.
