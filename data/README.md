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

The original experiments reused an existing local copy of the UCI outer ZIP.
The publication acquisition check downloaded the official archive and confirmed
that its extracted CSV has the same SHA-256 as the verified experimental data.
No observations were substituted or changed. `results/shared/data_provenance.json`
records the dataset checksum, column mapping, and acquisition method.

On a fresh run the loader downloads the official archive, extracts the named
members, and records acquisition metadata alongside the ignored raw files.
Every load verifies the raw bytes against the committed provenance before
assigning source row IDs. A mismatch is rejected. Existing provenance and split
assignments are never regenerated or overwritten; an existing CSV's origin is
not inferred. The expected CSV SHA-256 is
`74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`,
also recorded in [data_provenance.json](../results/shared/data_provenance.json).
See [the shared handoff](../HANDOFF.md) for validated experiment interfaces.
Downloading data requires internet access to UCI; installation requires package
access. The pinned certifi CA bundle validates HTTPS certificates independently
of a machine's Python certificate setup.

UCI documents chronological order (May 2008-November 2010), but complete record
timestamps and customer identifiers are not supplied. Source positions are not
invented calendar dates. `bank_00001` means the first data record after the
header; IDs are strings, deterministic, and excluded from predictors.

UCI lists CC BY 4.0; raw data remain excluded from this repository.
Attribution: Moro, S., Rita, P., and Cortez, P. (2014), Bank Marketing,
UCI Machine Learning Repository, DOI: 10.24432/C5K306.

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

The code exports collapsed cross-tabs (including zero-count combinations), exact
value cross-tabs, and audit summaries in `results/shared/contact_history*.csv`,
with full-audit and random-training scopes distinguished. No records or source
values were changed. The numeric pdays representation is unchanged; only the
misleading derived feature name and history interpretation were corrected.
Why the source uses 999 for some previous failures cannot be established from
this file and its documentation. Do not infer a cause or repair the raw values.

Cross-tabs describe the supplied fields; they do not establish why the sentinel
and other history fields differ.
