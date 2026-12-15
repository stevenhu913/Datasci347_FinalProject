# XGBoost on random and later records

We excluded call duration and selected the model separately within each training set.

| Protocol | Training prevalence | Test prevalence | Test AP | ROC-AUC | Test classification error |
|---|---:|---:|---:|---:|---:|
| chronological | 6.373% | 30.833% | 0.4631 | 0.6683 | 30.760% |
| random | 11.266% | 11.265% | 0.4454 | 0.7868 | 10.257% |

## Interpretation

The chronological split follows row order because the file lacks exact dates. The subscription rate rises sharply between the training and test periods. Compare average precision (AP) with the subscription rate in the corresponding test set.

These records describe customers the bank called. They cannot tell us who would have subscribed without a call.

## Reproduction

Run `python -m src.lucas.xgboost_temporal --protocol both --output-dir work/lucas-reproduction` from the repository root. Choose a new output directory for each run; existing prediction exports are protected.
