# Bank Marketing: Data Exploration and Logistic Regression

Steven Hu | Emory DATASCI 347 | November 28, 2026

## Abstract
This analysis asks whether bank campaign outcomes can be predicted from information available before a call. Using 41,188 UCI records, I compared L2 logistic regression with all 20 original inputs against the same method with duration excluded. Five-fold training cross-validation selected regularization strength by average precision (AP). On the common 8,238-record random test set, removing duration changed ROC-AUC from 0.931 to 0.773, AP from 0.587 to 0.425, and classification error from 9.13% to 10.34%. The duration-free model recalled 21.88% of subscribers at threshold 0.5. These are retrospective results; remaining feature availability and temporal generalization still require verification.

## Introduction
The bank has to choose whom to call before it knows how long a conversation will last. I fitted the same logistic model twice to see how much the recorded call length helps predict a term deposit (y=1). The model with duration shows what we can infer after a call. I use the model without it to rank contacts.

## Setup
The UCI file bank-additional-full.csv contains 41,188 records, 20 inputs, and 4,640 positive outcomes (11.27%). UCI orders records from May 2008 to November 2010, but complete timestamps and customer IDs are absent [1]. The audit found 0 null cells, 12 excess identical records, and 39,673 records with pdays=999. All observations, extreme values, and unknown categories were retained. A stable source row ID supports joins; it is not a customer ID and never enters the model.

Numerical columns are standardized; categorical columns use one-hot encoding with the alphabetically first training category omitted. Literal unknown labels are retained. Unseen categories map to zero indicators, equivalent to the reference encoding; this is safe computationally but cannot learn a new category effect. The pdays sentinel is represented by recorded days (zero when pdays=999) plus a neutral pdays_sentinel_999 flag; it does not identify all prior contact history. This uses the same original inputs and does not remove records. ColumnTransformer and Pipeline refit every learned transform within each CV training fold.

The random 80/20 split is stratified with seed 347; the training set has 32,950 records (3,712 positives) and the test set 8,238 (928 positives). Five shuffled stratified folds use the same seed and identical row assignments for both models. The same file also identifies the earliest 32,950 records for the separate chronological experiment. Some later records are in the random training set, so the chronological analysis starts with new fits.

For input x, p(x)=1/[1+exp(-(beta_0+x^T beta))], so beta_0+x^T beta is the log odds of subscription. Labels are positive when p>0.5. L2 penalizes squared coefficients (excluding the intercept), shrinking estimates to reduce variance at the cost of bias. Smaller C means stronger regularization. Both models use lbfgs, tolerance 1e-7, and at most 3,000 iterations. The grid C={0.01, 0.1, 1, 10, 100} is selected by maximum mean CV AP; exact ties favor smaller C. Test outcomes do not select C or thresholds. CV error is zero-one loss, averaged over five folds with sample SD [3-5].

Computing environment: Python 3.13.1, macOS-27.3-arm64-arm-64bit-Mach-O; NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.7.2, matplotlib 3.10.7. All fits converged. Training error describes fitted data; CV error estimates validation performance during selection, and held-out error evaluates the selected fit. The same folds were used to select C and report its validation score, so that score may be optimistic.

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

This downloads the UCI file if necessary and rebuilds the tables, figures and report. Run the command in a fresh copy to keep the original results. See [data sources](../data/README.md) and [instructions for the full project](../REPRODUCING.md).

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

Even without duration, the file describes the last call. I would check whether the bank had already chosen the channel and date at the time it ranked customers. The campaign count includes the current call. It would need to be reconstructed from the contact log. Interest rates and other economic indicators also need to match the values published by that date.

Random splits mix earlier and later campaigns. An economic indicator might identify a period that occurs in both training and testing. The chronological XGBoost experiment examines this concern separately. Four test records exactly match training records. Excluding those four predictions without refitting changes ROC-AUC by at most 0.0000112 and AP by 0.0000727. Recall and F1 stay the same. The original analysis retains all rows. Without customer IDs, I cannot rule out other repeated customers. I used one split and did not separately calibrate probabilities or estimate uncertainty intervals.

## Conclusion
Without call length, logistic regression reached ROC-AUC 0.773 and AP 0.425. At the 0.5 cutoff, it identified 203 of 928 subscribers (21.88%). Including duration increased that count to 375, but a bank cannot use the length of a future call to decide whom to contact. For a fixed call budget I would compare the highest ranked records directly. A new campaign would be needed to measure whether calling those customers increases subscriptions.

### Reproducing the analysis
The file results/shared/split_manifest.csv records the training and test assignments and the five validation folds. Join it to results/steven/logistic_predictions.csv on row_id. Each test record has a score for each logistic model and a constant zero score for the majority baseline. The latter represents a prediction of no subscription for every customer.

The [analysis notebook](../notebooks/steven_analysis.ipynb), [tables and figures](../results/steven/) and [PDF report](../reports/Steven_Analysis_Report.pdf) use the same data and split.

## References
[1] Moro, S., Rita, P., and Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5K306. https://archive.ics.uci.edu/dataset/222/bank+marketing. Variant-specific bank-additional-names.txt verified from archive.

[2] Moro, S., Cortez, P., and Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems 62, 22-31. DOI: 10.1016/j.dss.2014.03.001.

[3] Xiong, R. (2026). DATASCI 347, Lecture 3: Classification, September 9, pp. 11-16.

[4] Xiong, R. (2026). DATASCI 347, Lecture 7: Cross-Validation, September 23, pp. 4, 12, 16, 22.

[5] Xiong, R. (2026). DATASCI 347, Lecture 9: Regularization, September 30, pp. 9-10, 20-21.

[6] scikit-learn documentation: LogisticRegression and average_precision_score. https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html ; https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html .

[7] DATASCI 347 Course Project - 2026 Fall, pp. 3-4; Bank Marketing Project Proposal, p. 2 and pp. 3-5.
