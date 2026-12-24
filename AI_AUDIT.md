# AI_AUDIT - Errors made by the AI (Claude)

## 1. How this audit was made

We kept the errors Calude made in a document, and how we fixed the errors

## 2. Summary

| ID | Flaw | Type | Status |
|----|------|------|--------|
| A1 | Threshold chosen and scored on the same predictions | Evaluation bias | Measured: small (F1 −0.009). |
| A2 | Time presented as hour of day | Wrong assumption about the data | Corrected |
| A3 | log1p transformer broke get_feature_names_out | API misuse | Fixed and verified |
| A4 | scale_pos_weight computed on all training labels | Small label leakage inside CV | Quantified; not fixed |
| A5 | Random forest cut to 50 trees for the AI's own test speed | Undisclosed modelling change | Kept 50 trees |
| A6 | The output check compared the wrong cell: label mismatch | Faulty verification | Fixed and re-checked |
| A7 | Optimistic estimates: threshold, best-of-n, 3 vs 5 folds | Evaluation bias | Partly fixed; disclosed |
| A8 | Benchmark scores from a paper with another dataset and metric | Metric mismatch | Fixed in the text; checked against the paper |
| A9 | AutoML code did not run on a fresh kernel | Reproducibility | Fixed and verified |

## 3. Detailed entries

### A1 : The baseline threshold was chosen and tested on the same predictions

| Field | Entry |
|-------|-------|
| **Module / Author** | Baseline / Héloïse Moynot |
| **AI output** | The AI's code picked the threshold with the best F1 on the out-of-fold predictions, and then gave the precision, recall and F1 on these same predictions. These are the numbers on our slide 11 (precision 0.84, recall 0.78, 55 false alarms). |
| **How detected** | The threshold was very close to 1 (0.999998), so I looked at how it was chosen. I saw that it was chosen and scored on the same data, which is a small leak: the score is a bit too good. |
| **Root cause** | When you pick the best value on some data, the score on that same data is always a little optimistic. The AI did not separate the choice of the threshold from its evaluation. |
| **Fix** | I tested it. For each fold, I chose the threshold on the 4 other folds and applied it to the 5th one:<br>• Same data (slide 11): precision 0.8433, recall 0.7831, F1 0.8121, 55 false alarms<br>• Chosen on the other folds: precision 0.8430, recall 0.7672, F1 0.8033, 54 false alarms<br>The optimism is small: F1 drops by about 0.01 and we catch about 6 fewer frauds. So our slide numbers are a bit optimistic, but the conclusion does not change. |
| **Verification** | The first line gives exactly the numbers of the notebook and slide 11, so the test uses the same predictions. The second line only uses thresholds chosen without the evaluated fold. |
| **Residual risk** | The threshold is still chosen on train data only. The real value can only be checked on the test set, which we keep for the end. The probabilities are pushed up by the class weights, so the threshold is good for ranking but it is not a real probability. |

### A2 — Time treated as the hour of the day

| Field | Entry |
|-------|-------|
| **Module / Author** | Data preparation / Estelle HU |
| **AI output** | In Claude's first code, Time was turned into an hour (`(Time % 86400) / 3600`) and then encoded in sin/cos. The AI also said that there are more frauds at night |
| **How detected** | The Kaggle description does not say that the data starts at midnight. The AI itself said this was not guaranteed, but still used "hour of day" and "night" |
| **Root cause** | AI treated an assumption as a fact. Time is the number of seconds since the first transaction, so the result is a 24-hour cycle in elapsed time, not necessarily the real hour |
| **Fix** | The code did not change, Time_sin and Time_cos are sin and cos of 2π·Time/86400, numerically the same as the AI's formula. We corrected the notebook text (section 3) so that it makes no claim about the real hour |

### A3 — log1p transformer breaks feature names (API misuse)

| Field | Entry |
|-------|-------|
| **Module / Author** | AutoML pipeline / Estelle HU |
| **AI output** | amount_pipeline used `FunctionTransformer(np.log1p)` with no feature_names_out. |
| **How detected** | The cell that prints the selected features failed on a full run, because `ColumnTransformer.get_feature_names_out` does not work on this step. |
| **Root cause** | A FunctionTransformer without feature_names_out cannot name its output columns. I did not test the cell that uses get_feature_names_out before delivery. |
| **Fix** | `FunctionTransformer(np.log1p, feature_names_out='one-to-one')`. |
| **Verification** | The notebook ran from start to finish, including the feature-importance cell. |
| **Residual risk** | The step add_anomaly_features also has no feature_names_out, so asking the whole pipeline for its names would fail in the same way. The manual list must be updated if columns change |

### A4 — Class weight computed on all training labels (small leakage)

| Field | Entry |
|-------|-------|
| **Module / Author** | AutoML pipeline / Estelle HU |
| **AI output** | XGBoost used `scale_pos_weight = (legit / frauds)` computed on the whole training set before RandomizedSearchCV. |
| **How detected** | While listing every step that uses labels: the value uses the labels of the validation folds too. |
| **Root cause** | A statistic of the labels was computed outside the cross-validation loop. |
| **Fix** | Not applied. Quantified instead: with 226,602 legitimate and 378 frauds in train, the ratio is 599.48 on the whole train set and 598.29 or 600.27 in the training part of each of the 5 folds (−0.20% or +0.13%), because StratifiedKFold keeps the class share. |
| **Verification** | Computed on the real data with `StratifiedKFold(5, shuffle=True, random_state=42)`, the folds used by the search. |
| **Residual risk** | The leak is tiny and cannot change the ranking of the models. Putting the weight inside the pipeline would remove it. |

### A5 — The AI reduced the random forest to 50 trees without telling us

| Field | Entry |
|-------|-------|
| **Module / Author** | Model tuning / [Héloïse Moynot] |
| **AI output** | The AI changed the random forest from 100 trees to 50 to make its own test run faster. It did not tell us, and the change stayed in our notebook. XGBoost could use 100 or 200 trees, so the comparison between the two models was maybe not fair. |
| **How detected** | I went through the open points of this audit and checked the code in section 13. The random forest still had `n_estimators=50`. |
| **Root cause** | The AI changed a model setting to save time, without checking if it changed the results and without saying it. |
| **Fix** | I ran the random forest with 50 and with 100 trees, with the same settings and the same 5 folds as the baseline:<br>• 50 trees: AUPRC = 0.8138 (fold std 0.0315), 256 s<br>• 100 trees: AUPRC = 0.8128 (fold std 0.0316), 510 s<br>100 trees is not better. The difference is 0.001, much smaller than the difference between folds (about 0.03), and it takes twice as long. So we keep 50 trees and we say it in the report. |
| **Verification** | Before this test, I had to fix the notebook because it crashed on a fresh kernel: XGBClassifier was not imported and spw did not exist. After that, I re-ran the whole notebook. I got the same scores as before, to 4 decimals (XGBoost 0.8401, random forest 0.8138, baseline 0.7382), and the 50-tree test gives 0.8138 again. |
| **Residual risk** | We did not tune other random forest settings, like max_features. XGBoost and the random forest are still too close (gap 0.026) to say that one is really better. |

### A6 : Faulty check of the preserved outputs; label mismatch

| Field | Entry |
|-------|-------|
| **Module / Author** | Baseline / Tashaly Sobnack |
| **AI output** | I asked Claude to translate the labels of my baseline cell into English. It kept the real outputs that I had saved in the notebook. But its first check, which was supposed to prove that the outputs had not changed, looked at the wrong cell. It compared the import cell instead of the baseline cell, so it would have said "all good" no matter what. |
| **How detected** | Once the check was fixed, it compared the right cell and showed a difference. The saved output prints `AUPRC (CV, train) :` with capital letters, but the translated code printed `AUPRC (cv, train) :` in lowercase. So the code and the output on the screen did not match. |
| **Root cause** | The check itself was wrong, so it gave a false success. If I had trusted it, the notebook would have shown an output that its own code could not produce. |
| **Fix** | I made the label in the code identical to the label in the saved output. Then I re-ran the corrected check. |
| **Verification** | Reran the corrected check: the baseline stream output is identical |
| **Residual risk** | No residual riska |

### A7 - Optimistic estimates introduced by claude's design

| Field | Entry |
|-------|-------|
| **Module / Author** | Baseline / Tashaly Sobnack |
| **AI output** | Claude's evaluation design had three problems that made our scores look better than they are:<br>1. The best-F1 threshold was chosen and scored on the same out-of-fold predictions.<br>2. Each search score was the best of several tries.<br>3. The search was first set up with 3 folds while the baseline used 5. The code was later switched to 5 folds, but the notebook text and the slides still said 3 |
| **How detected** | Before writing the Week 3 comparison, I re-read the evaluation protocol step by step. I asked myself one question for each score: was the choice made on the same data as the measurement? For the threshold and for the search, the answer was yes. Then I compared the fold counts in the code and in the text, and they did not match. |
| **Root cause** | A choice made and measured on the same data is biased upward. Different fold counts change the score. |
| **Fix** | • I re-scored every tuned model in section 14 with the same 5 folds as the baseline, so all the scores can be compared.<br>• I wrote optimism in the limits of the notebook and of the report. |
| **Verification** | Section 14 was run on the real data: on the same 5 folds, XGBoost scores 0.840 and the random forest 0.814, against 0.7382 for the baseline. The notebook text and the slides were corrected to say 5 folds. |

### A8 — Benchmark scores from a paper with another dataset and metric

| Field | Entry |
|-------|-------|
| **Module / Author** | Benchmarks (Week 3, section 11) / Alice Quentrec |
| **AI output** | To put our results in context, the AI quoted F1 scores from Lopez-Ledezma and Velarde (2025), *Cyber Security Data Science: Machine Learning Methods and their Performance on Imbalanced Datasets*, arXiv 2505.04204 (0.845 for XGBoost, 0.831 for random forest, 0.681 for logistic regression). It presented them as coming from "this same dataset", next to a project whose main metric is AUPRC. |
| **How detected** | I opened the paper and read how its results were obtained. |
| **Root cause** | The AI did not check whether the paper used the same data, metric and protocol as we do. The paper is not only about our dataset, it reports F1 and not AUPRC, and it uses its own split and settings. |
| **Fix** | In the notebook (section 11), the text now gives the full title of the paper, says that it uses this dataset among others, and says clearly that its numbers cannot be compared directly with ours. |
| **Verification** | I checked the scores quoted by the AI against the results table of the paper. |
| **Residual risk** | The AI also wrote that SMOTE lowers F1 in most cases in that paper. This must be checked against the paper's tables before it is used in the report. |

### A9 — The AutoML code did not run from scratch

| Field | Entry |
|-------|-------|
| **Module / Author** | AutoML pipeline (Week 3, sections 12 and 13) / Alice Quentrec |
| **AI output** | The AutoML code used XGBClassifier without importing it, and gave XGBoost a variable called spw that was never defined (the class weight was stored in weight_rare_class). It also sorted the results table on "Auprc" while the column was named "auprc", which raised a KeyError. |
| **How detected** | The notebook seemed to work on my machine, because old variables from earlier runs were still in memory. When I re-ran it with Restart & Run all on a fresh kernel, it stopped with errors. |
| **Root cause** | The AI wrote the code in several pieces and did not check that the names matched between them, or that the notebook could run from top to bottom. My prompt did not ask for this either. |
| **Fix** | Added `from xgboost import XGBClassifier`, replaced `scale_pos_weight=spw` with `scale_pos_weight=weight_rare_class`, changed `sort_values("Auprc")` to `sort_values("auprc")`, and removed the duplicate cell. |
| **Verification** | I re-ran the whole notebook with Restart & Run all on a fresh kernel. It ran from start to finish without any error, and the results stayed the same: XGBoost 0.843, random forest 0.814, baseline 0.7382. |
| **Residual risk** | None known. The group should run Restart & Run all once more just before submitting. |
