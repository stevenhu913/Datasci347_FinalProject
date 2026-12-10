# XGBoost and Temporal Generalization

## 1. Introduction and research question

Our team investigates whether machine learning can identify bank customers likely to subscribe to a term deposit. This section asks two related questions: **(1)** How does XGBoost compare with the team's logistic regression and random forest models on the same random test set? **(2)** Does XGBoost maintain useful predictive performance when trained on earlier marketing records and tested on later ones?

XGBoost combines decision trees by adding them sequentially to improve the ensemble's predictions. Unlike a logistic regression, it can represent nonlinear relationships and interactions without specifying them beforehand. Unlike a random forest, which averages many separately fitted trees, boosting builds successive trees to improve the combined model. We therefore use it as a complementary modeling approach, while recognizing that it requires more tuning and may overfit.

## 2. Dataset and experimental setup

We use the UCI Bank Marketing dataset's `bank-additional-full.csv` version: **41,188 records** with a binary subscription outcome (`y`). We use the team's canonical **`no_duration`** feature set (19 original input variables), excluding call duration because it is known only after a call. This exclusion is necessary for pre-contact prediction, but **does not establish that all 19 remaining variables were available at the moment of a proposed contact**.

To answer the two research questions, we use the exact partitions and validation folds defined by the team's shared experiment framework:

| Protocol | Training set | Held-out test set | Model selection |
|---|---|---|---|
| Random | 32,950 randomly selected records | 8,238 records | Five-fold stratified cross-validation within random training records |
| Chronological | First 32,950 records in the dataset's source ordering | Final 8,238 records | Five-fold expanding-window (forward-chaining) validation within earlier training records |

These are **different held-out test populations**. The chronological split tests later *records*, not independently identified future campaigns with verified dates. We do not use later test labels to choose hyperparameters, and we do not reuse random-split tuning choices when fitting the chronological model. Preprocessing, including categorical encoding, is fitted anew within each training fold.

### Model training and tuning

We fitted an `XGBClassifier` with a binary logistic objective, `hist` tree method, random seed **347**, `subsample = 0.85`, `colsample_bytree = 0.85`, and L2 penalty `reg_lambda = 1.0`. We compared **four prespecified hyperparameter configurations**, rather than an exhaustive Cartesian grid:

| Candidate | Trees (`n_estimators`) | Maximum depth | Learning rate | Minimum child weight |
|---|---:|---:|---:|---:|
| 1 | 150 | 2 | 0.05 | 2 |
| 2 | 300 | 2 | 0.05 | 2 |
| 3 | 150 | 4 | 0.05 | 5 |
| 4 | 300 | 3 | 0.10 | 5 |

For each protocol, we selected the candidate with the highest **mean cross-validation average precision (AP)**, refitted it on the complete protocol-specific training partition, and evaluated it once on the relevant held-out test set. We report ROC-AUC and AP as threshold-independent ranking measures; precision, recall, F1, and classification error use the team's fixed **predicted probability > 0.5** decision rule.

## 3. Results

### 3.1 Selected configurations and cross-validation

| Quantity | Random split | Chronological split |
|---|---:|---:|
| Selected number of trees | 150 | 150 |
| Selected maximum depth | 4 | 2 |
| Selected learning rate | 0.05 | 0.05 |
| Selected minimum child weight | 5 | 2 |
| Mean training CV AP | 0.4785 | 0.0924 |
| SD of training CV AP across folds | 0.0155 | 0.0831 |

The chronological validation results varied considerably across the five forward-chaining folds, consistent with the difficulty of predicting later observations from earlier ones. Because the folds cover different periods and class prevalences, their mean AP should not be treated as directly interchangeable with the random-fold mean.

### 3.2 Held-out performance

| Metric | Random split | Chronological split |
|---|---:|---:|
| Training subscription rate | 11.27% | 6.37% |
| Test subscription rate | 11.26% | 30.83% |
| Test ROC-AUC | **0.7868** | **0.6683** |
| Test average precision (AP) | 0.4454 | 0.4631 |
| AP baseline (test subscription rate) | 0.1126 | 0.3083 |
| Test precision at threshold 0.5 | 62.17% | 50.81% |
| Test recall at threshold 0.5 | 22.84% | 7.40% |
| Test F1 | 0.3341 | 0.1292 |
| Test classification error | 10.26% | 30.76% |

The random-split model achieved ROC-AUC **0.7868**, showing reasonable separation between subscribers and nonsubscribers on that held-out sample. On the later records, ROC-AUC was **0.6683**, a substantially weaker result. Recall at the fixed 0.5 threshold was particularly low in the chronological experiment: only **7.40%** of actual subscribers were predicted as subscribers. This indicates that the fixed classification threshold was poorly suited to that later population, although the ROC-AUC above 0.5 indicates some remaining ranking information.

Importantly, chronological AP (**0.4631**) is numerically higher than random AP (**0.4454**), but the chronological test population also has a much higher subscription rate (**30.83%** rather than **11.26%**). Since AP depends on class prevalence, the larger chronological AP **does not mean temporal generalization is better**. As a descriptive comparison to the no-skill prevalence baseline, AP is about **3.95 times** prevalence in the random test and **1.50 times** prevalence in the chronological test; these are not causal measures of marketing benefit.

![Random-split precision–recall curve](../results/lucas/random/precision_recall.png)

![Chronological precision–recall curve](../results/lucas/chronological/precision_recall.png)

### 3.3 Comparison with teammates' models

For the **matched random test protocol using the duration-excluded features**, the team's published results are:

| Model | ROC-AUC | Average precision |
|---|---:|---:|
| Logistic regression (without duration) | 0.773 | 0.425 |
| Random forest (without duration) | 0.787 | 0.447 |
| **XGBoost (without duration)** | **0.787** | **0.445** |

XGBoost performed somewhat better than logistic regression but **about the same as random forest**. The additional complexity of boosting did not provide a clear improvement over the tuned random forest in this particular random-holdout comparison. These comparisons do not establish statistical superiority, and equivalent chronological results for the other model families would be needed to compare their temporal generalization directly.

### 3.4 Variation within the later held-out records

We divided the chronological test data into five successive, approximately equal-sized groups (not calendar months or separately identified campaigns). Their subscription rates and ROC-AUC values were:

| Successive group | Subscription rate | ROC-AUC |
|---|---:|---:|
| 1 | 7.95% | 0.571 |
| 2 | 12.74% | 0.573 |
| 3 | 35.50% | 0.574 |
| 4 | 46.93% | 0.534 |
| 5 | 51.06% | 0.633 |

The observed subscription rate rose sharply over these successive groups, while within-group ROC-AUC was relatively modest. These patterns suggest that the later records differ markedly from the earlier training population and that a pooled performance score may not describe performance consistently across time. This descriptive grouping was **not used for model or threshold selection**.

![Chronological held-out groups: AP and observed subscription rate](../results/lucas/chronological/later_test_chunks.png)

### 3.5 Feature importance

In the random-split model, `nr_employed` had the highest XGBoost built-in feature importance (approximately **47.4%** of the normalized importance values). In the chronological model, `cons_conf_idx` (consumer confidence index) ranked highest (approximately **23.3%**). Other important features included the prior contact outcome, the `pdays` sentinel indicator, interest-related measures, and month indicators. The different rankings are descriptive, can be influenced by correlated predictors, and **do not imply causal effects**.

![Random-split XGBoost feature importance](../results/lucas/random/feature_importance.png)

![Chronological XGBoost feature importance](../results/lucas/chronological/feature_importance.png)

## 4. Discussion and limitations

**Temporal shift.** The chronological training partition had a **6.37%** subscription rate, compared with **30.83%** in its test partition. This large shift is consistent with a change in the population or conditions represented by successive records. It may affect the probability calibration and usefulness of a fixed 0.5 cutoff. We therefore consider ranking metrics and within-period performance alongside classification error.

**Different test populations.** The random and chronological models were trained and tuned independently and evaluated on **different** holdouts. Their ROC-AUC differences illustrate the effect of changing the evaluation design but cannot by themselves isolate time as the sole cause of worse predictive performance. AP must be interpreted relative to the positive rate of each test population.

**Feature availability.** Call duration was excluded, but other fields (including contact timing, campaign counts, and potentially the publication timing of economic indicators) still require an as-of availability audit. We therefore describe these experiments as *duration-free*, rather than fully verified pre-call deployment models.

**Observational data.** The dataset includes records of customers who were contacted. Predicting subscriptions among previously contacted customers does not estimate the causal effect of contacting someone or the incremental number of subscriptions generated by a new targeting policy. No reliable customer identifier is available to group repeat contacts across partitions.

**Model complexity and generalizability.** The candidate grid is intentionally small. Results may change with a broader search, additional feature sensitivity analyses, model recalibration, or truly separate later campaign data. No threshold was tuned on the held-out test set.

## 5. Conclusion

XGBoost achieved performance comparable to a tuned random forest on the team's conventional random holdout and slightly exceeded the duration-excluded logistic regression baseline. However, predicting later observations was more difficult: chronological ROC-AUC fell to **0.6683**, and recall at the fixed 0.5 threshold was only **7.40%**. The sharp change in subscription prevalence makes clear why random-holdout scores alone are insufficient for judging usefulness in future marketing settings. Together, these results support reporting temporally appropriate validation, multiple metrics, and careful feature-availability limitations when developing predictive targeting models.

## 6. Reproduction

From the repository root, in the project's active Python environment:

```bash
python -m pip install -r requirements.txt
python -m src.lucas.xgboost_temporal --protocol both --output-dir work/lucas-reproduction
```

The requirements file already pins XGBoost and the other dependencies used in the acceptance checks. The final command uses a **new output directory**, because the experiment intentionally prevents overwriting previously saved prediction files. To inspect the original published outputs, see `results/lucas/random/`, `results/lucas/chronological/`, and `results/lucas/REPORT_AFTER_RUNNING.md`. The executed notebook is at `notebooks/lucas_xgboost_temporal.ipynb`. The team's shared experiment manifest, validation conventions, and dataset integrity checks are described in `HANDOFF.md`.

## 7. References

- UCI Machine Learning Repository. *Bank Marketing.* https://archive.ics.uci.edu/dataset/222/bank+marketing
- Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. https://doi.org/10.1016/j.dss.2014.03.001
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.* https://doi.org/10.1145/2939672.2939785
- Team repository: https://github.com/stevenhu913/Datasci347_FinalProject
