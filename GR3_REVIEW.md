# GR3 follow-up | Does warning timing improve fraud detection?

[Word addendum](GR3_Review_Update.docx) · [Source, charts and six-seed results](GR3_Experiments.zip) · [Shuffled predictions](GR3_decisions.csv.gz)

Extract the experiments archive and run `python check_decisions.py PATH_TO_GR3_decisions.csv.gz` from the extracted folder. Only the Python standard library is needed. The 100,020 shuffled rows contain the period, seed, test label and 18 binary decisions. IDs, individual risks and cutoffs are excluded. All 432 pooled metrics can be checked. Open Elliptic/GR3_Results.html offline for the main chart and review/READ_FIRST.md inside Elliptic for equal-budget comparisons. See Temporal/README.md for the additional networks.

The original 90th-percentile drift rule made no updates. The combined error and drift rule refitted once in six runs. Lower thresholds helped on this previously examined timeline. With eleven refits, drift timing achieved 63.50% illicit F1 against 60.47% for even spacing. With eight it achieved 62.31% against 57.92%. Neither paired comparison passed the adjusted 5% test. The late collapse persists. Independent future data are needed.

T-Finance and T-Social remain static checks because the provided files lack usable dates. DGraph-Fin is time ordered. Bitcoin Alpha and OTC measure negative ratings separately from fraud. The new runs are local. Original Kaggle evidence relates to the original experiments only.
