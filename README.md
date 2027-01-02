# GR3 · Fraud Detection on Transaction Graphs That Holds Up Over Time

**Team 64 · 22AIE213 Machine Learning Capstone**

Can a fraud detector keep finding illicit transactions with fewer model refreshes? On Elliptic, shift25 used three fewer refreshes than updating every period. Its 0.91 percentage point lead in illicit F1 remains uncertain. Evenly spacing the same 11 refreshes reached 60.47% F1. We tried warning thresholds after examining the original test outcomes, so the comparison is exploratory.

![Accuracy and illicit F1 versus refresh count](dashboard/refresh.png)

|43-input XGBoost policy|Refreshes per run|Accuracy|Precision|Recall|Illicit F1|
|---|---:|---:|---:|---:|---:|
|Fixed|0|91.37%|39.44%|61.05%|47.91%|
|Original combined|0.17|91.81%|41.60%|61.77%|49.65%|
|Every 5 periods|2|93.19%|48.28%|66.91%|56.08%|
|Every 3 periods|4|93.20%|48.33%|60.88%|53.84%|
|Every 2 periods|7|94.14%|53.95%|67.93%|60.11%|
|Shift50|8|94.53%|56.43%|69.59%|62.31%|
|Shift25|11|94.61%|56.76%|72.13%|63.50%|
|Every period|14|94.39%|55.33%|72.11%|62.59%|

The original 90th-percentile drift rule never fired. Only seed 42 triggered a useful combined refresh after period 38. Lowering both validation percentiles changes that behavior. [Exact two-sided paired tests](audit/paired.csv) give shift25 vs every1 p = 0.0625 and vs even11 p = 0.03125. Bonferroni over ten contrasts gives 0.625 and 0.3125. Six seeds share the same test periods. No adjusted comparison establishes superiority.

## Review or reproduce

- Download the [offline dashboard](dashboard/GR3_Dashboard.html) and open it in a browser. [Verification and training guide](GR3_REVIEW.md) · [Checklist](CHECKLIST.md)
- [Original 18 methods](GR3_predictions.csv.gz) and [23 additional methods](GR3_extensions.csv.gz) each have 100,020 rows. Join one to one on tx_id, period, seed and label. Each method provides risk, pred and cutoff columns. The rule is risk ≥ cutoff. These model outputs use the public anonymized Elliptic transaction keys and labels. No raw feature matrix is included.
- [All metrics](audit/scores.csv) · [Individual seeds](audit/seed_scores.csv) · [Individual periods](audit/period_scores.csv) · [Late F1](audit/late.csv) · [TreeSHAP by period](audit/attribution.csv)
- Run `python audit/review.py` after installing [requirements](requirements.txt). It recomputes both PR conventions, ROC-AUC, binary metrics, late scores and paired tests from the two exports. The legacy Kaggle notebooks, checkpoints, interim addendum and ZIP remain for provenance at [909bb7c](https://github.com/rtanish997-afk/GR3-Elliptic-Fraud-Detection/tree/909bb7cc8cd25929cc134393dc6fc99b1b24ac40). Use the six-seed tables here for the follow-up.

## Data and timing

[Elliptic, Weber et al.](https://arxiv.org/abs/1908.02591) · [Kaggle data card and known issues, 9 December 2026](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The input has 203,769 transactions and 234,355 directed edges. Unknown labels supply graph context only. Develop on periods 1–28, select cutoffs on 29–34, refit on 1–34 and test on 35–49 (16,670 labelled cases including 1,083 illicit). Score before updating. Same-period edges and period-end labels are assumed available unless specified.

The publisher documents future address history in f23–f94 and future spending in f131–f166. We also omit the supplied parent summaries f95–f130 to control which local inputs are aggregated. The main design uses f2–f22, their incoming means and log(1 + in-degree). Period determines order. The wider designs quantify the cost of exclusion. Incoming aggregation cannot remove future information already embedded in the local values.

|Inputs, no refresh mask|Fixed F1|Every period F1|Shift25 F1|
|---|---:|---:|---:|
|43 restricted|47.91%|66.01%|65.32%|
|93 local|69.21%|83.32%|83.47%|
|187 local + incoming + log degree|71.00%|83.83%|83.90%|
|165 published without period|75.28%|85.35%|85.19%|
|166 published with period|74.27%|85.16%|85.13%|

Removing the refresh mask reverses the small schedule ranking. Wider scores are retrospective. The original schedule comparison above uses a stability mask at refresh time.

## Graph learning and late drift

[100-epoch graph training](audit/deep.py) compares [GCN](https://arxiv.org/abs/1609.02907), [GraphSAGE](https://arxiv.org/abs/1706.02216) and [BWGNN](https://github.com/squareRoot3/Rethinking-Anomaly-Detection) with six validation configurations each. Recency-weighted loss shifted fixed XGBoost F1 from 47.91% to 49.67% and GCN from 29.06% to 31.30%. Warm updates reached 38.76% every period and 36.19% on shift25 dates. [Late alert budgets](audit/late.py) test sensitivity to two periods of additional label delay. See the dashboard for all periods and trade-offs.

![Eight largest mean absolute TreeSHAP contributors](dashboard/shap.png)

The fixed tree model relies most on f6 on average. These values are absolute log-odds contributions. They cannot establish a causal reason for deterioration. [Secondary benchmarks and timestamp audit](audit/TEMPORAL.md) separate static T-Finance and T-Social from DGraph-Fin and Bitcoin trust networks.

