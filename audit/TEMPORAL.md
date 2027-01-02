# GR3 | Time-ordered evaluation addendum

The released T-Finance and T-Social graphs available for this project contain no documented event times or chronological ordering. Their stratified random splits remain static checks. Row numbers, internal IDs and file dates cannot establish when an interaction occurred. To test these exact graphs over time, obtain dated interactions, time-valid features and information on when labels became available. No dates were imputed.

We inspected the [GADBench release](https://github.com/squareRoot3/GADBench) with [tensor_keys.py](tensor_keys.py). Its DGL v2 named arrays were label (offset 679126161) and feature (679755944) in T-Finance, feature (2385629570), label (2848114839) and two internal _ID entries (2894363418 and 2940612013) in T-Social. The [original authors’ split code](https://github.com/squareRoot3/Rethinking-Anomaly-Detection/blob/master/main.py#L20-L25) uses random stratification. No original ICML ZIP was found locally. We cannot establish the contents of unavailable archives. No named event timestamp or documented chronological key was available in the inspected releases.

[Static results](../study/static.csv) use 39,357 T-Finance nodes and a 200,000-node T-Social sample with 10 attributes, a stratified 80/20 split and 3 historical seeds. Mean illicit or anomaly F1 was 77.95% and 0.56% respectively. These are separate from the six-seed time studies.

## Financial fraud • DGraph-Fin
Using first source day, development training spans days 1–492, validation 493–656 and the final fit 1–656. Fixed XGBoost scores first-day users at day close using first-day links and prior target counts. In six seeds the full test reproduced the prior scores. The same six fraud cases per run in aggregate represent 1.78% recall and 0.92% mean F1. The data record interaction days but lack fraud confirmation dates, so this is retrospective.

|Days|Users|Positive labels|Mean caught|Mean F1|
|---|---:|---:|---:|---:|
|657–711|19,852|163|5|2.09%|
|712–766|24,172|111|1|0.39%|
|767–821|22,493|63|0|0.00%|

No seed detected any fraud case in the final window. High accuracy there reflects class imbalance. The windows establish a performance decline without identifying its cause.

## Additional temporal graph checks • negative ratings
Two Bitcoin trust networks provide recorded periods. The outcome is a rating below zero. These scores cannot establish financial fraud detection performance or replace a test on the two missing datasets.

|Network|Train|Validation|Test|Negative test ratings|Mean accuracy|Precision|Recall|F1|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Bitcoin Alpha|21,041|2,782|363|40|73.46%|20.37%|48.33%|28.61%|
|Bitcoin OTC|30,279|4,311|1,002|77|87.96%|32.33%|48.70%|38.51%|

Time bins 0–81 train, 82–108 select the F1 cutoff and 109–135 test. Each seed refits through bin 108. For both endpoints we count prior incoming and outgoing ratings, negative ratings and rating sums. All events in the same bin are scored before adding that bin to history. Past ratings become observable after their bin. Test counts are small because late bins have fewer ratings. Six seeds share one timeline.

## Reproduce
Use the original repository requirements. Download the following files beside trust.py and rename to Alpha.csv and OTC.csv respectively. Run python trust.py. Original benchmark pages are https://snap.stanford.edu/data/soc-sign-bitcoinalpha.html and https://snap.stanford.edu/data/soc-sign-bitcoinotc.html . The actual files used are the binned versions below.

- https://github.com/ykrmm/TemporalReceptiveField/blob/988343be74c3193853e19b75db1b8f49eb85e561/datasets/Bitcoin-Alpha/ml_Bitcoin-Alpha.csv
- https://github.com/ykrmm/TemporalReceptiveField/blob/988343be74c3193853e19b75db1b8f49eb85e561/datasets/Bitcoin-OTC/ml_Bitcoin-OTC.csv

For DGraph use https://www.kaggle.com/datasets/chenxi1228/dgraphfin-tgn-style and the existing GR3 repo at this revision. Run python windows.py ml_dgraphfin.csv.zip REPO/checkpoints/DGraph . dgraph_scores.csv with the project follow-up checkpoints for the extra three seeds. The package includes their weights and reference scores. Windows are evaluated without retraining. All CSV metrics are fractions.

