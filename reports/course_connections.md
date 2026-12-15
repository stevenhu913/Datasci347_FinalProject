# How the project applies DATASCI 347

The [project report](../README.md) asks which customers a bank should call. The table below links each method to its implementation and results.

| Concept | Application in this project | Evidence |
| --- | --- | --- |
| Binary classification and logistic regression | We predicted subscription probabilities and counted a prediction as positive above 0.5 | [LR implementation](../src/steven/logistic_regression.py), [held-out metrics](../results/steven/logistic_metrics.csv) |
| L2 regularization and complexity | We tried five values of `C`. Smaller values shrink the coefficients more | [Preprocessing/model pipeline](../src/preprocessing.py), [CV selection](../results/steven/logistic_cv_summary.csv) |
| Train/test separation | Fixed 80/20 assignments keep held-out outcomes out of fitting and tuning | [Manifest](../results/shared/split_manifest.csv), [partition validation](../src/validation.py) |
| Five-fold cross-validation and parameter selection | Models compare settings within training, with fresh learned preprocessing in every fold | [Shared interface](../src/experiment.py), [RF tuning](../results/andy/tuning_summary.csv), [XGBoost grid](../results/lucas/random/grid_search.csv) |
| Classification error and confusion matrices | Accuracy alone hides how often the bank misses subscribers. We also report precision and recall | [Shared evaluation](../src/evaluation.py), [Bobby's confusion counts](../results/bobby/confusion_tables.csv) |
| Ranking and precision-recall evaluation | We compared average precision (AP) with the subscription rate, which is the AP of a constant score | [LR curves](../results/steven/figures/05_roc_pr.png), [random test results](../results/shared/model_comparison_random.csv) |
| Decision trees | Recursive partitions allow nonlinear relationships and interactions | [RF source](../src/andy/random_forest.py), [Andy's notebook](../notebooks/andy_random_forest.ipynb) |
| Bagging, Random Forest and out-of-bag evaluation | For each training row, the out-of-bag prediction uses only trees that left that row out of their bootstrap samples | [RF analysis](../src/andy/random_forest.py), [leakage/OOB results](../results/bobby/leakage_table.csv) |
| Bias-variance tradeoff | Restricting forest depth and increasing leaf size raises training error while improving held-out AP | [Untuned/tuned results](../results/andy/comparison.csv) |
| Boosting | XGBoost adds trees sequentially to improve its regularized objective | [XGBoost source](../src/lucas/xgboost_temporal.py), [Lucas's report](lucas_methods.md) |
| Bootstrap standard errors | Paired test-row resampling estimates uncertainty in error changes with fitted models fixed | [Bootstrap implementation](../src/bobby/leakage.py), [saved SEs](../results/bobby/leakage_bootstrap.csv) |
| Coefficient interpretation and variable importance | We examined logistic coefficients, impurity reduction in Random Forest and average gain in XGBoost | [Coefficients](../results/steven/logistic_coefficients.csv), [RF importance](../results/andy/feature_importance.csv), [XGBoost importance](../results/lucas/random/feature_importance.csv) |

## What we learned from the call lists

**What information matters most?** We checked the data dictionary against the records. Of the contacts coded `pdays=999`, [4,110 had a previous failed contact](../data/README.md#prior-contact-discrepancy-and-correction). We kept a separate flag for that code. We also found [nine inputs](feature_availability.md) whose values might be unavailable when the bank builds a list. [Removing them together](../results/steven/sensitivity/comparison.csv) reduced the share of subscribers in the top 10% from 41.27% to 31.25%.

**Does the choice of metric change the conclusion?** We chose models by average precision in the main analysis. Bobby chose them by classification error in his [paired comparison](../results/bobby/leakage_bootstrap.csv). Under both rules, including the length of a completed call made test error look lower. The bank cannot use that information when choosing whom to call.

**What changes when the campaign changes?** With [824 calls](targeting_results.md) and perfect ranking, we could reach 824 of 928 subscribers on the random test set, or 88.79%. The [later test set](lucas_methods.md) had 2,540 subscribers. Even a perfect ranking could reach only 32.44% of them with the same budget. The change in the customer mix puts a limit on capture before we even fit a model.
