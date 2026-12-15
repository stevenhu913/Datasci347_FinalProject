# Data acquisition and preservation

Use **bank-additional-full.csv** only: 41,188 rows, 20 original predictors,
and target y. The data loader reads the semicolon separator, maps no/yes to 0/1,
and validates the full variant. Do not substitute the older bank-full.csv or a
10% sample. Raw data are excluded from version control.

The reproduction command downloads the official archive when the CSV is absent:

- [UCI dataset documentation](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- [Official outer ZIP](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip)

The outer archive contains `bank-additional.zip`; inside it use
`bank-additional/bank-additional-full.csv`. The loader also extracts the matching
`bank-additional-names.txt`, which documents the correct pdays=999 sentinel.
UCI's generic web table mixes older-variant information, so the variant-specific
names file is authoritative for this schema.

The training CSV and a fresh download from UCI have the same [SHA-256 checksum](../results/shared/data_provenance.json). The loader checks it before assigning row IDs and stops on a mismatch. To use a local copy, follow the [reproduction guide](../REPRODUCING.md).

UCI orders contacts from May 2008 to November 2010. The file lacks exact timestamps and customer identifiers. We use row numbers such as `bank_00001` to join predictions to contacts and exclude them from all models.

UCI distributes the data under CC BY 4.0. See Moro, Rita and Cortez (2014), [Bank Marketing](https://doi.org/10.24432/C5K306).

## Cleaning log

1. Preserve all 41,188 original rows in original order; retain 12 excess identical
   rows because they are not known recording errors. The file lacks customer IDs.
2. Replace dots in economic column names with underscores for snake_case;
   export the original-to-working mapping in the provenance file.
3. Encode only y: no=0, yes=1. Do not infer missing numeric values; no null cells
   are present. Retain categorical `unknown` as an explicit recorded category.
4. Create stable source row IDs for joins. Exclude IDs and target from X.
5. Inside each model pipeline, replace pdays=999 with pdays_days_or_zero=0
   plus pdays_sentinel_999=1. A valid recorded zero remains distinct via the flag.
   Other pdays values stay unchanged. Standardize both derived columns using
   training means and SDs. The flag is not interpreted as never contacted.
6. Standardize other numeric predictors and one-hot encode categorical predictors
   inside training folds. The first training category is omitted. Unseen levels
   encode to zeros; reference categories are saved in model_parameters.json.
7. Exclude duration from the primary candidate only. Keep all other features for
   the controlled comparison, with prediction-time concerns in data_dictionary.csv.
8. Do not remove extreme values, rebalance classes, or tune thresholds on test data.

## Prior-contact discrepancy and correction

The supplied names file describes pdays=999 as "client was not previously
contacted". That wording does not agree with all other source fields:

| pdays | previous | poutcome | Full-file count |
| --- | --- | --- | ---: |
| 999 | 0 | nonexistent | 35,563 |
| 999 | >0 | failure | 4,110 |
| !=999 | >0 | failure | 142 |
| !=999 | >0 | success | 1,373 |

`previous=0` agrees exactly with `poutcome=nonexistent`. Figure 2 therefore uses
`previous>0` to indicate recorded contacts before the current campaign. The
original figure incorrectly used `pdays!=999` for this definition, missing 4,110
full-file records (3,296 in random training). The corrected training groups have
28,440 records with previous=0 and 4,510 with previous>0.

The [cross-tabulations](../results/shared/contact_history_crosstab.csv) show counts for the full data and the random training set. The source does not explain why some prior failures have a value of 999. We corrected the figure and the name of the indicator, keeping the raw values and numeric encoding unchanged.
