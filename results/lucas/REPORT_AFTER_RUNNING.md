# XGBoost and Temporal Generalization — measured results

All metrics below are computed by the checked-out team code and original dataset.
Feature set: `no_duration` (19 inputs; not guaranteed fully pre-call safe).
All tuning was performed on the respective training partition only.
No predictions from random-split models are used to tune chronological models.

| Protocol | Training prevalence | Test prevalence | Test AP | ROC-AUC | Test classification error |
|---|---:|---:|---:|---:|---:|
| chronological | 6.373% | 30.833% | 0.4631 | 0.6683 | 30.760% |
| random | 11.266% | 11.265% | 0.4454 | 0.7868 | 10.257% |

## Interpretation

The chronological split evaluates performance on later *records*, not independently identified campaigns or dates.
Different test periods and very different positive-class prevalence mean random and chronological AP scores cannot be compared as if they measured the same test population.
The chronological training period has a much lower subscription rate than the later test period. This shift complicates model calibration and fixed 0.5 decisions.
Look at the held-out ROC/PR curves, selected CV folds, and successive test chunks before drawing conclusions. AP should be compared with the prevalence baseline for its own test set.
The outcomes are observational. Ranking past contacted customers does not measure causal response to additional calls.
Call duration is excluded. Other input availability has not been verified as-of each decision time. Do not claim deployable pre-call predictions.

## Reproduction

Run `python -m src.lucas.xgboost_temporal --protocol both --output-dir work/lucas-reproduction` from the repository root. Choose a new output directory for each run; existing prediction exports are protected.
