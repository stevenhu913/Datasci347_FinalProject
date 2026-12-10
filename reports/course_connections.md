# How the project applies DATASCI 347

This project studies binary subscription prediction and the conditions under which its evaluation is useful. The [final README](../README.md) presents the research argument; this page maps concepts to actual code and results. It does not claim new algorithms or infer undocumented lecture coverage.

| Concept | Application in this project | Evidence |
| --- | --- | --- |
| Binary classification and logistic regression | A sigmoid converts a linear predictor to subscription probability; threshold 0.5 gives labels | [LR implementation](../src/steven/logistic_regression.py), [held-out metrics](../results/steven/logistic_metrics.csv) |
| L2 regularization and complexity | Five `C` values vary shrinkage; smaller `C` imposes stronger regularization | [Preprocessing/model pipeline](../src/preprocessing.py), [CV selection](../results/steven/logistic_cv_summary.csv) |
| Train/test separation | Fixed 80/20 assignments keep held-out outcomes out of fitting and tuning | [Manifest](../results/shared/split_manifest.csv), [partition validation](../src/validation.py) |
| Five-fold cross-validation and parameter selection | Models compare settings within training, with fresh learned preprocessing in every fold | [Shared interface](../src/experiment.py), [RF tuning](../results/andy/tuning_summary.csv), [XGBoost grid](../results/lucas/random/grid_search.csv) |
| Classification error and confusion matrices | Error describes all mistakes; precision and recall expose different consequences under imbalance | [Shared evaluation](../src/evaluation.py), [Bobby's confusion counts](../results/bobby/confusion_tables.csv) |
| Ranking and precision-recall evaluation | ROC-AUC and AP complement threshold-based metrics; constant-score AP equals prevalence | [LR curves](../results/steven/figures/05_roc_pr.png), [canonical random comparison](../results/shared/model_comparison_random.csv) |
| Decision trees | Recursive partitions allow nonlinear relationships and interactions | [RF source](../src/andy/random_forest.py), [Andy's notebook](../notebooks/andy_random_forest.ipynb) |
| Bagging, Random Forest and out-of-bag evaluation | Bootstrap samples and random feature choices diversify trees; unused bootstrap rows give OOB estimates | [RF analysis](../src/andy/random_forest.py), [leakage/OOB results](../results/bobby/leakage_table.csv) |
| Bias-variance tradeoff | Restricting forest depth and increasing leaf size raises training error while improving held-out AP | [Untuned/tuned results](../results/andy/comparison.csv) |
| Boosting | XGBoost adds trees sequentially to improve its regularized objective | [XGBoost source](../src/lucas/xgboost_temporal.py), [Lucas's report](lucas_methods.md) |
| Bootstrap standard errors | Paired test-row resampling estimates uncertainty in error changes with fitted models fixed | [Bootstrap implementation](../src/bobby/leakage.py), [saved SEs](../results/bobby/leakage_bootstrap.csv) |
| Coefficient interpretation and variable importance | LR describes conditional directions; tree summaries describe fitted split credit on different scales | [Coefficients](../results/steven/logistic_coefficients.csv), [RF importance](../results/andy/feature_importance.csv), [XGBoost importance](../results/lucas/random/feature_importance.csv) |

AP is recall-increment-weighted precision, not trapezoidal PR-AUC. CV fold SD and bootstrap SE are different uncertainty summaries, and neither is presented as a confidence interval. RF Gini importance and XGBoost normalized average split gain are not comparable causal or probability effects.

## Extensions beyond a basic classifier comparison

The project extends the standard fitting exercise in five concrete ways:

1. **Prediction-time information.** Duration ablation quantifies reliance on a variable known after the decision. The [availability audit](feature_availability.md) also documents unresolved remaining inputs.
2. **Choice of selection metric.** The primary models maximize CV AP, while Bobby's distinct experiment minimizes CV classification error. The conclusion about duration survives both rules without treating the fitted models as identical.
3. **Data semantics.** Cross-tabs expose 4,110 inconsistent recency sentinels. The model keeps a neutral sentinel flag, and EDA defines prior history using recorded previous contacts.
4. **Later-record evaluation.** XGBoost uses an independent forward-chaining selection protocol rather than reusing random-trained fits. Changing prevalence helps explain why AP alone cannot summarize the comparison.
5. **A decision under a budget.** [Targeting](targeting_results.md) translates fixed held-out rankings into predetermined contact fractions without retraining or choosing a favorable test threshold.

These are methodological and practical extensions. UCI already warns about duration, and Moro et al. (2014) already investigate prediction, targeting and temporal evaluation. Our work is an undergraduate empirical comparison using shared artifacts, not the invention of leakage analysis, boosting or bank targeting.

## Relation to the official assessment

The [official project guidelines](https://docs.google.com/document/d/1DwONQ-F60IPUglpuqEIstMyX9YBNX1BJjLjb10ClsWk/edit) assign equal weight to course relevance, documentation/code structure and meaningful extensions. The method-to-evidence table supports the first criterion. The [README](../README.md), [handoff](../HANDOFF.md), validated source modules and reproduction commands support the second. The five extensions above support the third. The [final acceptance audit](../FINAL_SUBMISSION_AUDIT.md) gives the evidence-based Good/Average/Below Average assessment and any remaining limitations; it does not guarantee an instructor grade.
