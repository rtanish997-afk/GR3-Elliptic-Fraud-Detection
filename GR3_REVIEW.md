# Reproduce the follow-up review

Use Python 3.12 and run from the project root. The two compressed tables are the primary evidence. Scoring needs no Kaggle account or raw data.

```sh
python -m pip install -r requirements.txt
python audit/review.py
python -m unittest discover -s tests -v
python dashboard/build.py
```

The verifier checks matching keys, decisions, bounds, period counts and all five result tables. To regenerate tables intentionally run `python audit/review.py --write`. Average precision uses the step definition. PR_AUC uses trapezoids. Illicit is 1. F1 is zero with zero true positives for this test set. Rates are fractions. Mean F1 pools each seed’s rows before averaging across seeds. Never count the six runs as six independent datasets.

## Recreate from the source data

Download the [Elliptic data](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) and place the three CSVs directly under data/raw. Retain the versioned Kaggle trees, historical cutoffs, study/psi.csv and study/ks.csv. Run in a clean clone using a new output directory. The existing Kaggle models for 42, 123 and 2026 are reused. The other seeds are 7, 314 and 999. CPU kernels or different package builds can change decisions close to a threshold.

```sh
python src/preprocess.py
python verify.py data/raw
python audit/rebuild.py data/raw
python audit/bwgnn.py
python audit/protocol.py
python audit/score.py
python audit/reproduce.py ../gr3-new-run
```

The original three-seed replay is a historical control. For optional separate Kaggle verification run `python check_kaggle.py PATH_TO_GR3_verified_results.zip` using the executed verification notebook output. The new CPU experiments extend that control. The regeneration driver compares both regenerated tables and TreeSHAP with this release. It does not redownload data. For secondary studies follow [the temporal protocol](audit/TEMPORAL.md) from audit/. Run `python audit/tensor_keys.py PATH_TO_GADBENCH` and `python study/static.py PATH_TO_GADBENCH` from the root for the static inspection and checks.

## Method key

* fixed holds the original model. everyN refreshes after N completed test periods. even8 and even11 round equally spaced interior points of the 15-period interval. shiftN requires both the mean population stability index (PSI) and mean Kolmogorov–Smirnov distance (KS) to exceed their respective validation percentiles N. combined also permits a validation-calibrated classification error warning at the 90th percentile. After period 49 there is no remaining decision to update.
* Original updates retain features below their validation PSI limit plus the 22 most stable. Refit on the last four labelled periods and 1,500 older sampled cases with 0.93 per-period weight decay. The x43, x93, x187, x165 and x166 comparisons use identical update dates, no mask and the matching fixed thresholds. Fixed columns are fixed, x93fixed, x187fixed, full165 and full166 respectively.
* weighted and GCNweighted use the older centroid weights. GCNtuned, SAGE and BetaMLP are the earlier compact baselines. deepGCN, deepSAGE and deepBWGNN are in [deep.py](audit/deep.py). For each architecture select the highest validation F1 of six configurations at seed 42. Recalibrate on validation per seed and refit through period 34. Each fit uses 100 full-batch epochs with AdamW, cosine learning rate, LayerNorm and dropout. Two graph propagations use symmetric normalized adjacency for GCN and incoming means plus self for GraphSAGE. BWGNN applies three degree-two beta filters to trainable embeddings and mixes them through a hidden layer. These are implementations for this protocol.
* decay and deepGCNDecay use mean-normalized weights 0.95 raised to the age in periods during initial training. gnnEvery and gnnShift warm-start this GCN for four epochs per update at 15% of the base learning rate on the latest four periods. Fixed and updated models keep their own validation cutoffs.
* rolling maximizes F1 over the preceding four test periods. budget0 and budget2 use the same fixed risks, estimating prevalence as (positives + 1)/(rows + 2) in four periods ending at t−1 or t−3. Take the current score quantile at one minus twice that prevalence, bounded below by zero. Before sufficient history, use the original cutoff. Ties can increase the number of alerts. This assumes snapshot access. Delay is simulated for this threshold only.
* Exact two-sided tests compare the absolute mean paired difference against all 64 sign reversals including ties. Multiply by 10 and cap at one for the family in [paired.csv](audit/paired.csv). These comparisons and threshold choices were made post hoc. The correction does not undo selection on test outcomes.

The earlier ZIP, interim Word addendum, shuffled decisions, results/ and kaggle/ document prior stages. The [current index](README.md), audit/ tables and dashboard supersede their summaries.
