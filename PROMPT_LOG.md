# 0. use of AI

Main one used: Claude

The logs were worked on with AI for the traduction:

| Production                                          | Emplacement               | entry   |
|-----------------------------------------------------|---------------------------|---------|
| Learning plan                                       | Notebook «learning plan»  | Entry 1 |
| baseline et the AI’s correction                     | Notebook section baseline | Entry 2 |
| Explication of variables V1–V28 and standardisation | Used for the EDA          | Entry 3 |
| Benchmarks, AutoML v0.1                             | Notebook sections AutoML  | Entry 4 |

# 1. Method for reading our logs

Each entry includes the prompt, its context, the response generated, and an assessment based on four safeguards given in the project brief:

- **Schema:** Were the data columns, types, and dimensions clearly described?

- **Leakage boundary:** Were the boundaries preventing data leakage clearly specified?

- **Assumptions to verify:** Were the assumptions that needed to be checked explicitly identified?

- **Fallback:** Was an alternative solution defined in case of failure?

## Entry 1 - Tashaly SOBNACK: log 1: Planification and avoiding leakage

**Context:** At the start of step 2, after we shared the project brief and the link to the Kaggle dataset. I also shared the notebook with the code and results we had for the exploratio of data

**Prompt:** "Here is the model I chose for the baseline. I’m working on training the data. Help me avoid information leakage, because otherwise it costs 4 points. we must remove the duplicates and fit every trained step (scaler, feature selection, resampling, threshold) only on the training data,

Check and correct if my code follows these ideas, and others that avoid leakage."

**AI response:** Ther are several leakage problems. The model was evaluated on the test set, and the scaler was fitted outside the cross-validation. No Pipeline was used, even though it is a safe way to avoid leakage. The AI proposed code with a Pipeline and sent back a notebook. The baseline was rewritten with a Pipeline, and corss_val_predict was applied to the training data only.

Here is the code it proposed:

```python
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_curve, average_precision_score)

baseline = Pipeline([
    ("preprocess", preprocess),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
])

cv = StratifiedKFold(5, shuffle=True, random_state=42)

# Predictions only on the train set, made out-of-fold
proba = cross_val_predict(baseline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
pred = (proba >= 0.5).astype(int)   # evaluation at the default threshold

auprc = average_precision_score(y_train, proba)
print(classification_report(y_train, pred))
print("AUPRC (cv, train):", round(auprc, 4))

precision, recall, _ = precision_recall_curve(y_train, proba)
cm = confusion_matrix(y_train, pred)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax[0],
            xticklabels=["Legitimate", "Fraud"], yticklabels=["Legitimate", "Fraud"])
ax[0].set(title="Confusion matrix (out-of-fold)", ylabel="Actual", xlabel="Predicted")
ax[1].plot(recall, precision, label=f"Baseline (AUPRC = {auprc:.4f})")
ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (out-of-fold)")
ax[1].legend(); ax[1].grid(True)
plt.tight_layout(); plt.show()
```

**Self-evaluation and correction with the four guardrails**

| **Guardrail**         | **Is it in the prompt?** | **Why**                                                                                                                                                                                                  |
|-----------------------|--------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Schema                | Yes                      | The notebook was shared, which contained the exploration of data                                                                                                                                         |
| Leakage boundary      | Yes                      | We asked to remove duplicates, and to fit every trained step (scaler, selection, resampling, threshold) on the training data only. I also mentioned the train/test split or keeping the test set locked. |
| Assumptions to verify | Partly                   | We asked the AI to check our code against these ideas and others. But we did not list any assumption to check.                                                                                           |
| Fallback              | **No**                   | We did not say what to do if the proposed solution fails.                                                                                                                                                |

## Entry 2 - Estelle Hu: Preprocessing choices

**Context**: At the start of the Pipeline section of the notebook, duplicates had already been removed, the data had been split into training and test sets (stratified 80/20), and PCA had already been applied to V1-V28. I also gave the AI the df.describe() results of the training set.

**Prompt**: " I want to build a machine learning pipeline to prepare the data, create and select features, and compare models like logistic regression, decision tree, random forest, svn and xgboost. I want to avoid data leakage. Since the dataset already has pca features, i'm not sure what other transformations are needed. Can you look at the statistics and suggest what to do, why, and whether each step should be done before or inside the pipeline?"

**What the AI answered:**

- Six steps: log1p(Amount),Time as sine and cosine, with the original Time removed, RobustScaler on V1–V28 and Amount, an optional Amount_is_zero, SelectKBest(f_classif) inside the pipeline, class weights, with SMOTE as an option

- Advice not to redo the PCA, not to remove outliers, and not to impute or encode

- It also generated a notebook, although I had only asked for explanations

**What we kept and changed:**

- **Kept:** log1p and RobustScaler for Amount, Time_sin and Time_cos, SelectKBest inside the pipeline, and class weights

- **Changed:** StandardScaler instead of RobustScaler for V1–V28. Time is encoded before the split, which is safe because it is computed row by roW

- **Not used:** Amount_is_zero and SMOTE

**What went wrong**

- The AI presented Time as the hour of the day and talked about "night". It had itself warned that Time = 0 might not be midnight, but used the idea anyway. We corrected the notebook text

- One figure it gave was wrong for our data

**Verification**

I checked the AI's claims on our training set after the transformations were already in the notebook. This was done with Claude's help in a separate script, so it is not in the final notebook.

- **Amount skewness**: 14.39 before log1p, 0.16 after. The AI had said about 17 before

- **Fraud rate in the first six hours of the 24-hour cycle:** 0.46% against 0.14% for the rest. We cannot call it night, because Time = 0 is not necessarily midnight

- **Amount = 0:** 18 frauds among 1,430 transactions (1.26% against 0.17% ). Too few frauds to be sure, and the "card testing" explanation cannot be verified

- **Weak features:** V13, V15 and V22-V26 had the lowest f_classif scores, as the AI said. But SelectKBest chose k = "all" for all five models, so removing features never helped among the combinations tried

- **Time ablation:** with the best tuned XGBoost, 5-fold AUPRC was 0.8368 with Time_sin and Time_cos and 0.8350 without (average over three fold splits). The difference is within the noise

**Self-assessment**

| Safeguard             | Present? | Why                                                                                           |
|-----------------------|----------|-----------------------------------------------------------------------------------------------|
| Schema                | Partly   | I provided df.describe() and the preprocessing steps, but not the data types or dataset shape |
| Leakage boundary      | Yes      | I asked whether each transformation should be done before or inside the pipeline              |
| Assumptions to verify | No       | I did not ask the AI to distinguish facts from assumptions                                    |
| Fallback              | No       | I did not ask what to do if a transformation did not improve the results                      |

**If I had to write it again today**
"Give explanations only, do not generate a notebook. For every claim about the data, explain how I can check it myself, and separate verified facts from assumptions. What should we do if the Time signal is not reliable?"

**What I learned**
Asking where each transformation goes was the most useful part of my prompt. I should also have asked which suggestions were assumptions, because the AI's figures were not always right.

## Entry 3 - Alice Quentrec: Prompt 3 first version of our AutoML

**Context**

We had just finished the baseline (a logistic regression with class weights). The nextstep was Step 2: trying several models and tuning their settings. I shared the brief for this step and asked for a complete first version, with code that everyone in the group could easily understand.

**Prompt**

*(Sent in French. Translated here by me, content unchanged.)*

Data preparation (missing values, encoding, scaling) is already done. Variables V1 to V28: already done (anonymised PCA), Amount, Class has 492 frauds: 0.172% of the dataset. Already done: duplicates removed, baseline = logistic regression with class_weight="balanced", evaluated with cross-validation on the train set.

Create an AutoML v0.1 pipeline that covers:

Data preparation: missing values, encoding, scaling

Feature engineering: creation and selection

Model selection (decision tree, logistic regression, SVM, random forest, XGBoost). You can suggest others, but justify the choice

Hyperparameter optimisation

Then write the evaluation protocol, the risks and failure modes

Don't forget, we absolutely must avoid leakage. No leakage at all: everything that learns from the data (scaler, selection, resampling, threshold) is fitted on the training folds only, inside a Pipeline.

Don't touch the test set except for the final evaluation

Finally, write simple a simple code with comments in it

**What the AI answered**

**It suggested:**

- two new columns computed from V1–V28: V_norm (how far the transaction is from the "centre") and V_max_abs(its most extreme value);

- feature selection with SelectKBest;

- the five models, tuned with RandomizedSearchCV and scored on AUPRC;

- an evaluation protocol, a table of risks and a plan for the next steps.

To put our results in context, it also quoted scores from a paper: Lopez-Ledezma and Velarde (2025), *Cyber Security Data Science: Machine Learning Methods and their Performance on Imbalanced Datasets*, arXiv 2505.04204.

**What I did with it**

I added the pipeline to the notebook (sections 11 to 13). The results are good: XGBoost reaches 0.843 and the randomforest 0.814, against 0.7382 for the baseline.

What went wrong

- The code did not run on a fresh kernel. XGBClassifier was never imported, and the model used a variable called spwthat did not exist: it was actually named weight_rare_class. It worked on my machine because old variables werestill in memory. We noticed it when we re-ran everything with Restart & Run all.

- The final table crashed: it was sorted on "Auprc" while the column was called "auprc" (KeyError).

- The paper citation needed checking. The paper does exist, but it is not only about our dataset, and its numbers are not computed with our metric or our protocol. So we cannot compare them directly.

- My prompt contradicted itself: I wrote that data preparation was already done, then asked for it again. So part of the answer was useless.

These issues are detailed in AI_AUDIT.md (flaw, root cause, fix, check).

**Verification**

I added the missing XGBClassifier import, replaced spw with weight_rare_class, and fixed the column name used to sort the results table. I then re-ran the whole notebook with Restart & Run all on a fresh kernel, and it ran from start to finish without any error. Finally, I opened the paper (arXiv 2505.04204) and checked the scores quoted by the AI against itsresults table. [Keep one sentence: "The scores matched the paper." OR "The scores did not match the paper: …"]

**Self-assessment**

| Safeguard             | Present? | Why                                                           |
|-----------------------|----------|---------------------------------------------------------------|
| Data schema           | Yes      | Columns, number of frauds and what was already done are given |
| Leakage boundary      | Yes      | The rule is written in full, test set included                |
| Assumptions to verify | No       | I did not ask the AI to check its code or the paper's numbers |
| Fallback              | No       | Nothing planned in case the search was too slow               |

**If I had to write it again today**

Data preparation is already done, so don't redo it. Only add: two or three new features built from V1–V28, feature selectioninside the pipeline, and the five models tuned with RandomizedSearchCV on the same 5 folds as the baseline, scored on AUPRC. The code must run on a fresh kernel: import everything and define every variable. If you quote a paper, give me its exact title and link, and tell me whether it uses the same dataset and the same metric as we do. If the search takes more than 20 minutes, reduce the number of trials.

**What I learned**

The most useful part of my prompt was describing the data and the leakage rule. What was missing was askingfor code that runs on a fresh kernel and for sources I could check. I now ask for both every time.

## Entry 4 - Heloïse MOYNOT: Prompt features and hyperparameters

**- Context :**

The baseline was done (logistic regression, AUPRC 0.7382 with 5-fold CV). I shared the baseline results and df.describe() with the AI. The next step was to try other models, work on the features and tune the hyperparameters.

**- Prompt :**

Here are the steps already done. Now here are the models I chose: XGBoost, random forest, logistic regression, linear SVM and decision tree. In this step I need to experiment with the features and tune the hyperparameters. With what you know about my dataset, and my goal given by the baseline, tell me what steps to follow. Which function should I use to find the best hyperparameters? How do I choose the best features, and with which functions? Tell me which ones are relevant for this project and dataset. Above all we must avoid leakage, so give me the steps in the right order. If the search is too long, reduce the number of iterations. Don't touch the test set, we keep it for the end."

**- What the AI answered :**
- Rules: everything on the train set, with the same 5 folds as the baseline. Every step that learns (selection, scaler, model) goes inside the Pipeline. Scoring = average_precision (AUPRC), target to beat: 0.7382. Test set lockeduntil the end.
- Order: features first, then hyperparameters, then re-evaluate everything on the same 5 folds, then one final test.
- Functions: RandomizedSearchCV as the main choice, GridSearchCV for small grids, HalvingRandomSearchCVor Optuna as options. Nested CV would be ideal but is expensive.
- It said that LinearSVC has no predict_proba, but average_precision still works with decision_function.

**- What I did with it :**

I shared this plan with the group and it was used for sections 12 to 14 of the notebook.

**- Verification :**
- The final notebook follows the main rules: RandomizedSearchCV with the same 5 folds as the baseline, scoring="average_precision", SelectKBest inside the Pipeline, test set not used.
- The LinearSVC point was true: the linear SVM got a score (AUPRC 0.7618) without any error.
- Not everything was followed: the AI said "features first, then hyperparameters", but the notebook tests bothtogether in one search. It also proposed loguniform for C, and the notebook uses a simple list.
- On 5 December, I re-ran the whole notebook on a fresh kernel and got the same scores to 4 decimals (seeAI_AUDIT A5 and A10).

**Self-assessment :**

| **Safeguard**         | **Present?** | **Why**                                                                                                          |
|-----------------------|--------------|------------------------------------------------------------------------------------------------------------------|
| Data schema           | Partly       | I gave df.describe() and the baseline results, but not the class counts or the columns in the prompt itself      |
| Leakage boundary      | Yes          | I asked for the steps in the right order to avoid leakage, and to keep the test set for the end                  |
| Assumptions to verify | No           | I did not ask the AI what could go wrong, for example the 50 trees or the threshold (foundlater, see A5 and A10) |
| Fallback              | Yes          | I asked to reduce the number of iterations if the search was too long                                            |

** **

**- If I wrote it again today :**

I would give the class counts (378 frauds in train) and say "same 5 folds as the baseline" directly. I would also ask: "Whatcould make our scores too optimistic?". That question would have found the threshold problem earlier.

**- What I learned :**

Asking for the right order of the steps was useful, because the AI put everything that learns inside the pipeline. But the AI does not check its own results. I found the two real problems myself (the 50 trees and the threshold) by running the code again.
