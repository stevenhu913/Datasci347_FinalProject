# What can the bank know before calling?

The intended prediction is a subscription ranking **before the next contact**. A useful variable must exist in the bank's records at that moment, with the same definition used during training. This audit describes all 20 original predictors in `bank-additional-full.csv`; it does not certify a deployment dataset.

Working column names replace UCI dots with underscores. The [source mapping](../results/shared/data_provenance.json), [machine-readable dictionary](../results/shared/data_dictionary.csv) and [data notes](../data/README.md) preserve the original meanings.

| Original predictor (working name) | Availability category | Required check before a pre-call use |
| --- | --- | --- |
| Age (`age`) | Potentially available | Use a dated customer snapshot valid before the contact |
| Occupation (`job`) | Potentially available | Confirm the occupation was recorded before scoring; retain unknown values |
| Marital status (`marital`) | Potentially available | Confirm a pre-call snapshot rather than a later record update |
| Education (`education`) | Potentially available | Verify recording time and category definitions |
| Credit default (`default`) | Potentially available | Verify status as of scoring; unknown does not establish default |
| Housing loan (`housing`) | Potentially available | Use the loan status known before the contact |
| Personal loan (`loan`) | Potentially available | Use the loan status known before the contact |
| Last contact channel (`contact`) | Requires verification | The export describes the last contact. A proposed channel must be known/planned before scoring and defined consistently |
| Last contact month (`month`) | Requires verification | A planned date may be known, but the recorded completed-contact month is not automatically a valid pre-call value |
| Last contact weekday (`day_of_week`) | Requires verification | Apply the same planned-date and scoring-time check as month |
| Completed call length (`duration`) | Clearly retrospective | Known after the call ends. Exclude from pre-call ranking; retain only as a diagnostic benchmark |
| Current-campaign contact count (`campaign`) | Requires verification | Includes the current contact. Reconstruct the appropriate as-of count rather than using the final recorded total |
| Recorded days since prior campaign (`pdays`) | Potentially available; semantics unresolved | Verify pre-call history and preserve the 999 sentinel separately. It does not establish that no earlier contact occurred |
| Previous-campaign contact count (`previous`) | Potentially available | Confirm the count excludes current/future contacts and uses a pre-call history snapshot |
| Previous-campaign outcome (`poutcome`) | Potentially available | Confirm the earlier campaign outcome existed before scoring |
| Employment variation (`emp_var_rate`) | Requires verification | Quarterly indicator: use historically released values with publication lags and revision handling |
| Consumer price index (`cons_price_idx`) | Requires verification | Monthly indicator: use release dates and values available at the scoring time |
| Consumer confidence (`cons_conf_idx`) | Requires verification | Monthly indicator: check publication timing and revisions |
| Three-month Euribor (`euribor3m`) | Requires verification | Daily market rate: use an observation/release time that precedes scoring. It is not the bank's offered deposit rate |
| Employment-level indicator (`nr_employed`) | Requires verification | Quarterly macroeconomic indicator: use release-date/as-of joins. It is not the customer's employment or bank staffing |

`y` is the outcome, and `row_id` is a source-record join key. Neither is a predictor. Row IDs are not unique customer identifiers and cannot establish repeated-customer independence.

## The recency sentinel

The original description labels `pdays=999` as no earlier contact, but the [full-file audit](../results/shared/contact_history_audit.csv) finds 4,110 such records with `previous>0` and `poutcome=failure`. The model uses `pdays_days_or_zero` and `pdays_sentinel_999`, standardized inside fitting folds. The flag means only that the recorded value is 999. EDA defines prior history using `previous>0`. We do not repair source values or infer why the inconsistency occurs.

## Existing feature sets

The ordered definitions are in [feature_sets.json](../results/shared/feature_sets.json).

| Feature set | Raw inputs | Experimental status |
| --- | ---: | --- |
| `full` | 20 | Completed LR/RF retrospective diagnostics including duration |
| `no_duration` | 19 | Completed primary LR/RF/XGBoost comparisons; remaining availability unverified |
| `conservative_precall_candidate` | 10 | Exploratory logistic regression with the same random split and fixed `C=1` |

The conservative candidate retains age, occupation, marital status, education, credit-default status, housing/personal loans, recorded recency, previous-contact count and previous-campaign outcome. It excludes duration, recorded contact channel/month/weekday, current-campaign count and all five economic indicators. The retained fields still need valid pre-call snapshots and the sentinel audit.

### What happens if the bank cannot use the nine uncertain inputs?

We revisited the ten fields listed before this check in the [feature definitions](../results/shared/feature_sets.json). The primary results were already known. This is an exploratory sensitivity analysis on the original random holdout, with no independent new test sample.

We fixed L2 logistic regression at `C=1`, the training-CV choice for both original logistic fits. The [reduced transformer](../src/preprocessing.py) uses the same training-only scaling, recency split and categorical encoding on the ten retained inputs. We fitted it on the same 32,950 training records with no additional tuning. We then ranked the same 8,238 test records by score, breaking ties by ascending row ID.

Removing the nine inputs together lowered average precision from 0.425 to 0.305 and reduced the number of subscribers in the top 824 from 383 to 290. The smaller model still selected 3.12 times as many subscribers as expected under random selection. This comparison measures the joint contribution of the excluded variables under this model. It cannot tell which variables would actually be unavailable or how much any single field contributed.

See the [comparison](../results/steven/sensitivity/comparison.csv), [held-out scores](../results/steven/sensitivity/predictions.csv) and [implementation](../src/sensitivity.py). To repeat only this analysis from the repository root, run `python -m src.sensitivity --output-dir work/feature-check` with a new output directory. This uses the published 19- and 20-input fits and retrains the ten-input model. The full workflow regenerates all three.

## What the current results establish

Duration ablation measures dependence on completed-call information. Fold-local preprocessing prevents learned transformations from seeing validation observations. Separate chronological development tests later source records without borrowing random-trained fits. These checks address different problems; none certifies that every remaining feature was available at scoring time.

Before operational use, the bank would need timestamped customer/history snapshots, release-aware economic joins, customer identifiers, and prospective evaluation. The current targeting analysis describes historical ranking among already-contacted records and does not estimate causal effects of calling.
