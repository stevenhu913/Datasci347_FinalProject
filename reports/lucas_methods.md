# XGBoost and Temporal Generalization

## 1. Introduction and research question

We compared XGBoost with logistic regression and Random Forest on the same test records, then trained a separate XGBoost model to predict later contacts. The second comparison matters because campaign conditions can change over time.

XGBoost builds a sequence of trees. Each new tree adjusts the predictions of the previous ones. This lets the model capture interactions without having to choose them in advance.

## 2. Dataset and experimental setup

We used 41,188 records from UCI’s `bank-additional-full.csv` and predicted whether each contact ended in a subscription (`y`). We excluded call duration because it becomes known only after the call. The [input review](feature_availability.md) covers the other 19 fields.

| Protocol | Training set | Held-out test set | Model selection |
|---|---|---|---|
| Random | 32,950 randomly selected records | 8,238 records | Five-fold stratified cross-validation within random training records |
| Chronological | First 32,950 records in the dataset's source ordering | Final 8,238 records | Five-fold expanding-window (forward-chaining) validation within earlier training records |

The file gives the order of contacts but lacks exact dates. We tuned each model on its own training records and learned the preprocessing steps anew within each fold.

### Model training and tuning

We fitted an `XGBClassifier` with a binary logistic objective, `hist` tree method, random seed **347**, `subsample = 0.85`, `colsample_bytree = 0.85`, and L2 penalty `reg_lambda = 1.0`. We compared **four prespecified hyperparameter configurations**, rather than an exhaustive Cartesian grid:

| Candidate | Trees (`n_estimators`) | Maximum depth | Learning rate | Minimum child weight |
|---|---:|---:|---:|---:|
| 1 | 150 | 2 | 0.05 | 2 |
| 2 | 300 | 2 | 0.05 | 2 |
| 3 | 150 | 4 | 0.05 | 5 |
| 4 | 300 | 3 | 0.10 | 5 |

For each split, we chose the highest mean validation average precision (AP) and refitted that model on all training records. We used scores for ROC-AUC and AP and a cutoff of `p > 0.5` for the classification metrics.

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

AP varied much more across the five chronological folds. Each fold covered a different period with a different mix of subscribers.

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

At the 0.5 cutoff, the chronological model missed over 92% of subscribers. Its AP rose slightly, but the baseline rose much faster. AP was 3.95 times the subscription rate on the random test set and 1.50 times the rate on the later records.

![Random-split precision–recall curve](../results/lucas/random/precision_recall.png)

![Chronological precision–recall curve](../results/lucas/chronological/precision_recall.png)

### 3.3 Comparison on the random holdout

All three models used the same 19 inputs and random test set.

| Model | ROC-AUC | Average precision |
|---|---:|---:|
| Logistic regression (without duration) | 0.773 | 0.425 |
| Random forest (without duration) | 0.787 | 0.447 |
| **XGBoost (without duration)** | **0.787** | **0.445** |

The two ensembles had similar ROC-AUC and AP. They also picked [749 of the same 824 records](../results/bobby/targeting/call_list_overlap.csv) for a 10% call budget. We tested only XGBoost on later records.

### 3.4 Variation within the later held-out records

We split the later records into five consecutive groups of about equal size. These groups follow row order and may span multiple campaigns.

| Successive group | Subscription rate | ROC-AUC |
|---|---:|---:|
| 1 | 7.95% | 0.571 |
| 2 | 12.74% | 0.573 |
| 3 | 35.50% | 0.574 |
| 4 | 46.93% | 0.534 |
| 5 | 51.06% | 0.633 |

Subscription rates climbed from about 8% to 51%. ROC-AUC within every group was lower than the pooled 0.6683. The model may distinguish periods with high and low subscription rates more easily than it distinguishes individual contacts within a period. We did this check after fitting the model.

![Chronological held-out groups: AP and observed subscription rate](../results/lucas/chronological/later_test_chunks.png)

### 3.5 Feature importance

The employment indicator `nr_employed` led the random model’s normalized average gain (47.4%). The consumer confidence index `cons_conf_idx` led the chronological model’s (23.3%). Correlated predictors can share information, so the rankings tell us which splits the model used without establishing causal effects.

![Random-split XGBoost feature importance](../results/lucas/random/feature_importance.png)

![Chronological XGBoost feature importance](../results/lucas/chronological/feature_importance.png)

## 4. Discussion and limitations

The chronological model learned from a sample in which 6.37% subscribed. On later records the rate was 30.83%. Such a change could affect probability calibration and make the same cutoff less useful. We tried only four settings and kept the cutoff fixed throughout.

The training and test populations both changed between runs. We cannot attribute the drop in ROC-AUC to elapsed time alone. We also lack customer IDs to check for repeat contacts. Everyone in the data received a call, so the records tell us little about who would have subscribed without one.

## 5. Conclusion

For a fixed call budget, the change in lift matters more than the small increase in AP. At 824 calls, XGBoost selected 4.38 times as many subscribers as expected by chance on the random holdout and 1.52 times as many on later records. We would check performance on a new campaign before relying on either estimate.

## 6. Reproduction

From the repository root, in the project's active Python environment:

```bash
python -m pip install -r requirements.txt
python -m src.lucas.xgboost_temporal --protocol both --output-dir work/lucas-reproduction
```

Choose a new output directory for each run. Compare the new scores with the [published results](../results/lucas/REPORT_AFTER_RUNNING.md) or inspect the [notebook](../notebooks/lucas_xgboost_temporal.ipynb). The [reproduction guide](../REPRODUCING.md) covers the full project.

## 7. References

- UCI Machine Learning Repository. *Bank Marketing.* https://archive.ics.uci.edu/dataset/222/bank+marketing
- Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. https://doi.org/10.1016/j.dss.2014.03.001
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.* https://doi.org/10.1145/2939672.2939785
- Team repository: https://github.com/stevenhu913/Datasci347_FinalProject
