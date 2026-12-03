# Bank Marketing: Data Exploration and Logistic Regression

Steven Hu | Emory DATASCI 347 | November 28, 2026

## Abstract
This analysis asks whether bank campaign outcomes can be predicted from information available before a call. Using 41,188 UCI records, I compared L2 logistic regression with all 20 original inputs against the same method with duration excluded. Five-fold training cross-validation selected regularization strength by average precision (AP). On the common 8,238-record random test set, removing duration changed ROC-AUC from 0.931 to 0.773, AP from 0.587 to 0.425, and classification error from 9.13% to 10.34%. The duration-free model recalled 21.88% of subscribers at threshold 0.5. These are retrospective results; remaining feature availability and temporal generalization still require verification.

## Introduction
The target is whether a contacted client subscribes to a term deposit (y=1). A useful pre-call model could prioritize limited calling capacity, but predictors must exist at the moment a list is scored. Call duration is only known after the conversation, so including it answers a different, retrospective question. This contribution covers preprocessing, EDA, and logistic regression; Random Forest, XGBoost, main temporal evaluation, and targeting analysis remain with the assigned teammates.

## Setup
The exact file is bank-additional-full.csv: 41,188 records, 20 inputs, and 4,640 positive outcomes (11.27%). UCI orders records from May 2008 to November 2010, but complete timestamps and customer IDs are absent [1]. The generic UCI page also describes older variants; those were not used. The audit found 0 null cells, 12 excess identical records, and 39,673 records with pdays=999. All observations, extreme values, and unknown categories were retained. A stable source row ID supports joins; it is not a customer ID and never enters the model.

Numerical columns are standardized; categorical columns use one-hot encoding with the alphabetically first training category omitted. Literal unknown labels are retained. Unseen categories map to zero indicators, equivalent to the reference encoding; this is safe computationally but cannot learn a new category effect. The pdays sentinel is represented by recorded days (zero when pdays=999) plus a neutral pdays_sentinel_999 flag; it does not identify all prior contact history. This uses the same original inputs and does not remove records. ColumnTransformer and Pipeline refit every learned transform within each CV training fold.

The random 80/20 split is stratified with seed 347; the training set has 32,950 records (3,712 positives) and the test set 8,238 (928 positives). Five shuffled stratified folds use the same seed and identical row assignments for both models. A second manifest assigns the earliest 32,950 records to chronological training and the latest 8,238 to testing without shuffling. That protocol is handed to Lucas without fitting a temporal model here. The protocols overlap: random training includes chronological-test rows. Develop them separately; do not transfer fits, CV folds, or test-informed choices.

For input x, p(x)=1/[1+exp(-(beta_0+x^T beta))], so beta_0+x^T beta is the log odds of subscription. Labels are positive when p>0.5. L2 penalizes squared coefficients (excluding the intercept), shrinking estimates to reduce variance at the cost of bias. Smaller C means stronger regularization. Both models use lbfgs, tolerance 1e-7, and at most 3,000 iterations. The grid C={0.01, 0.1, 1, 10, 100} is selected by maximum mean CV AP; exact ties favor smaller C. Test outcomes do not select C or thresholds. CV error is zero-one loss, averaged over five folds with sample SD [3-5].

Computing environment: Python 3.13.1, macOS-27.3-arm64-arm-64bit-Mach-O; NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.7.2, matplotlib 3.10.7. Versions are pinned. There were no unresolved convergence warnings. Training error describes fitted data; CV error estimates validation performance during selection, and held-out error evaluates the selected fit. Selected-C CV results may be mildly optimistic because the same folds select C; no nested-CV claim is made.

| Protocol | Partition | N | Positive N | Positive rate |
| --- | --- | --- | --- | --- |
| random | test | 8,238 | 928 | 11.26% |
| random | train | 32,950 | 3,712 | 11.27% |
| chronological | test | 8,238 | 2,540 | 30.83% |
| chronological | train | 32,950 | 2,100 | 6.37% |

Install Python 3.13, create a virtual environment, and run:

```bash
python -m pip install -r requirements.txt
python -m src.steven.run
```

The command acquires the exact nested UCI CSV if absent, executes the notebook, generates all CSVs and seven figures, writes the PDF and this Markdown, and verifies the outputs. See data/README.md and HANDOFF.md for acquisition and teammate examples. No personal absolute paths are encoded. Raw observations are ignored by Git.

## Results
### Training exploratory analysis
All model-development plots use only the random training set. In age groups, subscription rates were 16.17% (n=4,527) for ages 17-29 and 41.28% (n=940) for ages 60+. These differences reflect observed campaign composition, not causal age effects. Figure 1 also shows occupation, education, credit status, and loan groups, with counts to expose sparse categories. The dataset has no account-balance predictor; financial characteristics here are limited to credit default and loan indicators.

![Figure 1. Customer profiles; counts shown, * n < 100.](../results/steven/figures/01_customer_profiles.png)

Figure 1. Customer profiles; counts shown, * n < 100.

Prior campaign success was associated with a subscription rate of 65.85% (n=1,098), compared with 8.79% (n=28,440) when poutcome=nonexistent. Figure 2 defines history by previous>0, not pdays!=999. The full-file audit found 4,110 records with pdays=999, previous>0, and poutcome=failure; previous=0 agrees exactly with poutcome=nonexistent. The source labels 999 as no prior contact, but that meaning is inconsistent here. We preserve all fields and flag the unresolved semantics. Contact-count associations do not establish effects of additional calls.

![Figure 2. Prior history uses previous=0 versus previous>0; counts shown. The pdays sentinel does not define this grouping.](../results/steven/figures/02_contact_history.png)

Figure 2. Prior history uses previous=0 versus previous>0; counts shown. The pdays sentinel does not define this grouping.

Training call-duration medians were 164 seconds for non-subscribers and 448 seconds for subscribers. Figure 3B displays durations up to 1,800 seconds for readability; longer observations remain in analysis. Rates across source deciles range from 2.70% to 46.71%. Source blocks are order-based, not reconstructed calendar dates. Because this plot uses random training rows across the source period, it is not a substitute for a future-period evaluation.

![Figure 3. Imbalance, post-call durations, and sequential source blocks.](../results/steven/figures/03_imbalance_duration_sequence.png)

Figure 3. Imbalance, post-call durations, and sequential source blocks.

Euribor and the number-employed indicator have training Pearson correlation r=0.945; Euribor and employment variation have r=0.972. Such redundancy can distribute coefficient effects across predictors. The raw pdays correlation includes its sentinel and should not be read as a pure elapsed-time relation. Credit-default unknown labels have subscription rate 5.07% (n=6,827), versus 12.89% (n=26,123) for known labels. Unknown is informative about the recording process, not evidence of a particular credit status.

![Figure 4. Numerical redundancy and unknown labels.](../results/steven/figures/04_quality_redundancy.png)

Figure 4. Numerical redundancy and unknown labels.

### Logistic regression
CV selected C=1 with duration and C=1 without duration. Table 1 shows all grid values; classification error is at threshold 0.5, while AP summarizes probability ranking. AP is the recall-increment-weighted mean of precision, not trapezoidal PR-AUC [6]. The always-no baseline has CV error 11.27% +/- 0.01 percentage points. The reported CV SD measures fold variability, not a confidence interval or uncertainty from future distribution shift.

| C | Duration CV error | No-duration CV error | Duration AP | No-duration AP |
| --- | --- | --- | --- | --- |
| 0.01 | 8.97 +/- 0.18% | 9.90 +/- 0.25% | 0.5982 | 0.4542 |
| 0.1 | 8.83 +/- 0.12% | 9.94 +/- 0.31% | 0.6010 | 0.4591 |
| 1 | 8.82 +/- 0.10% | 10.00 +/- 0.26% | 0.6016 | 0.4600 |
| 10 | 8.81 +/- 0.11% | 10.01 +/- 0.28% | 0.6015 | 0.4598 |
| 100 | 8.81 +/- 0.11% | 10.00 +/- 0.28% | 0.6015 | 0.4598 |

| Random-test metric | Always no | LR + duration | LR - duration |
| --- | --- | --- | --- |
| Classification error | 0.1126 | 0.0913 | 0.1034 |
| Accuracy | 0.8874 | 0.9087 | 0.8966 |
| Balanced accuracy | 0.5000 | 0.6884 | 0.6007 |
| Precision | 0.0000 | 0.6533 | 0.6152 |
| Recall | 0.0000 | 0.4041 | 0.2188 |
| F1 | 0.0000 | 0.4993 | 0.3227 |
| ROC-AUC | 0.5000 | 0.9311 | 0.7725 |
| Average precision | 0.1126 | 0.5866 | 0.4252 |

The always-no model attains 88.74% accuracy yet has zero recall and F1: it misses all 928 test subscribers. Its constant score gives ROC-AUC 0.5 and AP equal to prevalence. The duration-free LR improves AP to 0.425, but at threshold 0.5 it identifies only 203 subscribers and misses 725. The with-duration LR identifies 375 subscribers. No alternative threshold was selected.

Removing duration increases held-out classification error by 1.21 percentage points, decreases ROC-AUC by 0.159, decreases AP by 0.161, and decreases recall by 18.53 percentage points. Selected-C CV error rises by 1.18 percentage points. Training errors are 8.73% with duration and 9.86% without it. The paired comparison quantifies dependence on post-call information; its higher performance is not available before calling.

![Figure 5. Test ROC and precision-recall curves.](../results/steven/figures/05_roc_pr.png)

Figure 5. Test ROC and precision-recall curves.

![Figure 6. Test confusion matrices.](../results/steven/figures/06_confusion_matrices.png)

Figure 6. Test confusion matrices.

## Discussion
Positive coefficients increase conditional log odds; negative ones decrease them. For example, poutcome_success has coefficient 0.737 (odds ratio 2.09) relative to previous outcome failure, holding other encoded inputs fixed. contact_telephone has coefficient -0.720 relative to cellular; campaign has coefficient -0.140 per training SD. One-hot coefficients compare against an omitted category; numerical coefficients refer to one training SD, including the binary pdays-sentinel flag. Figure 7 therefore compares conditional effects on different input scales, not universal feature importance. L2 shrinks coefficients, and correlated economic predictors can redistribute effects or change signs across samples. No coefficient is a causal effect. All coefficients and reference categories are exported.

![Figure 7. Duration-free coefficients; conditional scales differ.](../results/steven/figures/07_coefficients.png)

Figure 7. Duration-free coefficients; conditional scales differ.

Removing duration is necessary but does not certify deployment safety. Recorded contact channel, month, and weekday refer to the last call; they require a planned channel/date known at scoring time. campaign includes the current call and needs an as-of count. Quarterly and monthly indicators require historical release dates and revision-aware joins; a final period value may not have existed before a call. Daily Euribor also needs an appropriate observation-time lag. Client records and previous outcomes require confirmed pre-call snapshots. The duration-free fit is consequently a conditional candidate, not a validated production targeting model.

The random split mixes earlier and later economic regimes and can reward time proxies. Chronological split prevalence differs substantially in the shared partition summary; Lucas should use forward-chaining validation entirely inside that training period if tuning. Customer IDs are absent, so repeated-client separation is unverified. Four test records match training records exactly. Excluding only their saved predictions changes ROC-AUC by at most 0.0000112 and AP by 0.0000727; recall and F1 are unchanged. This is negligible relative to the duration comparison; primary results retain all rows, with no refitting. The study uses one split and no uncertainty intervals. Probabilities were not calibrated separately. Observed outcomes are limited to contacted customers: ranking does not establish causal marketing lift or outcomes for people never contacted.

## Conclusion
Under a fixed retrospective random split, duration-free logistic regression achieves ROC-AUC 0.773 and AP 0.425, while its default-threshold recall is 21.88%. The duration comparison shows how prediction timing changes the interpretation of reported performance. The contribution goes beyond a classroom classifier through fold-local sentinel handling, a controlled duration comparison, availability documentation, and stable shared artifacts. Further team evaluation should establish temporal generalization and assess targeting under a defensible scoring-time feature contract.

### Team handoff
Andy and Lucas can call load_data(), then join split_manifest.csv one-to-one on row_id. The shared file also records random validation-fold IDs (test rows use -1); cv_indices() returns matching relative training indices. Model-specific preprocessing is acceptable if partitions stay fixed. Lucas should use only chronological training rows for temporal development; random-protocol fits are not temporal fits. Bobby can join logistic_predictions.csv to the manifest: each random-test row has true_label, model_id, split_id, predicted_probability, and predicted_label. The always-no score is identically zero rather than an estimated calibrated probability. No teammate models or targeting experiments are implemented here.

Outputs: results/shared/ contains the dictionary, provenance, split manifest, partition summary, and history cross-tabs. results/steven/ contains the audit, EDA tables, CV results, train/test metrics, held-out predictions, coefficients, parameters, environment, duplicate sensitivity, and verification status. notebooks/steven_analysis.ipynb is executed and editable; reusable logic is in src/. reports/Steven_Analysis_Report.pdf is the analysis PDF. Raw data and local-only materials are excluded from version control.

## References
[1] Moro, S., Rita, P., and Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5K306. https://archive.ics.uci.edu/dataset/222/bank+marketing. Variant-specific bank-additional-names.txt verified from archive.

[2] Moro, S., Cortez, P., and Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems 62, 22-31. DOI: 10.1016/j.dss.2014.03.001. The paper studies a broader dataset; its reported performance is not claimed as this experiment.

[3] Xiong, R. (2026). DATASCI 347, Lecture 3: Classification, September 9, pp. 11-16. Supplied local course slides.

[4] Xiong, R. (2026). DATASCI 347, Lecture 7: Cross-Validation, September 23, pp. 4, 12, 16, 22. Supplied local course slides.

[5] Xiong, R. (2026). DATASCI 347, Lecture 9: Regularization, September 30, pp. 9-10, 20-21. L2 shrinkage adapted to logistic loss, rather than the lecture RSS example.

[6] scikit-learn documentation: LogisticRegression and average_precision_score. https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html ; https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html .

[7] DATASCI 347 Course Project - 2026 Fall, pp. 3-4; Bank Marketing Project Proposal, p. 2 and pp. 3-5. Supplied project references.
