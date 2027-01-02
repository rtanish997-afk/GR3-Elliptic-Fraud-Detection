# GR3 · Follow-up verification record

|Check|Outcome|
|---|---|
|Original probability export|108 runs, 540 metrics passed. Earlier shuffled decisions agree on 432 metrics.|
|Combined score audit|41 methods, 246 seed results, 3,690 period results, 41 late rows and ten paired contrasts passed.|
|Unit tests|15 passed, zero failed. See tests/test_gr3.py.|
|Kaggle archive check|720 period rows and 300,060 decisions checked by check_kaggle.py.|
|Local checkpoint replay|verify.py passed 720 rows for the historical 45 combinations. audit/rebuild.py, audit/bwgnn.py and audit/score.py completed.|
|Protocol|audit/protocol.py verified hashes, masks, transforms, 21 shift comparisons and 495 update decisions.|
|Ablation|Five representations × three policies × six seeds. No mask for these refits.|
|Graph tuning|GCN, GraphSAGE and BWGNN completed six validation configurations each at 100 epochs, then six seeds. Recency training and both update policies completed.|
|Late periods|Both quantile budgets tested. Pooled late F1 fell to 5.03% and 4.74% with immediate and delayed labels. The late collapse remains unresolved.|
|Secondary checks|DGraph-Fin windows matched the six reference F1 scores. Bitcoin Alpha and OTC chronological checks reproduced. Named tensor scan found no timestamp in either available static graph.|
|Reporting|Dashboard and Word results use audit/ tables. The Word copy for Forms carries the final revision and student details separately.|

[Reproduction commands](GR3_REVIEW.md) · [Scores](audit/scores.csv) · [Paired tests](audit/paired.csv) · [Period F1](audit/late.csv)

The historical Kaggle execution covers the original models only. New fits ran locally. The fresh-run driver assembles the individual training stages and was not run a second time end to end. A new independent timeline and dated releases of T-Finance and T-Social would be needed to resolve the remaining research limitations.
