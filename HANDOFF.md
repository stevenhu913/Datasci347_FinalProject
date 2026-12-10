# Completed project handoff and reproduction

All four contributions are integrated. Steven owns the original audit/EDA/LR and shared framework, Andy owns Random Forest, Lucas owns XGBoost and chronological evaluation, and Bobby owns leakage/bootstrap/integration/targeting. The [README](README.md) is the final research report; this document is the operational guide.

## Quick verification

With the pinned [environment](requirements.txt) installed, run:

```bash
python -m src.reproduce verify --output-dir work/verification
```

This command also runs the complete automated test suite; a second test invocation is unnecessary. To run only the tests after acquiring the data, use `python -m unittest discover -s tests -v`.

Verification recomputes held-out metrics and contact-budget results from committed predictions, compares canonical outputs, checks the official raw checksum and manifest/CV contracts, and runs the automated tests. Initial verification may acquire the ignored official dataset if absent. Neither path tunes models on test outcomes. The [acceptance audit](FINAL_SUBMISSION_AUDIT.md) records actual commands, test counts, environment, times and any remaining blockers.

## Full experimental reproduction

```bash
python -m src.reproduce full --output-root work/full-reproduction --jobs 4
```

The output root must be new and empty. The orchestrator makes an isolated `project/` copy and keeps regenerated outputs, executed notebooks, logs and timing information there. It does not replace published artifacts in this checkout. Optional `--raw-data /path/to/bank-additional-full.csv` uses an existing checksum-validated official file. Default acquisition uses the official UCI archive. See [data acquisition](data/README.md).

The following member commands describe the individual interfaces. Run them **inside the isolated copy**, not over reviewed published files:

```bash
python -m src.steven.run
python -m src.andy.random_forest --output-dir results/andy --jobs 4
python -m src.lucas.xgboost_temporal --protocol both --output-dir results/lucas
python -m src.bobby.leakage --output-dir results/bobby --jobs 4 --retune
python -m src.bobby.integration
python -m src.bobby.targeting
```

Steven's supported workflow executes his notebook and regenerates the original report. Andy and Bobby notebooks read their analysis outputs; Lucas's notebook supports his workflow. The orchestrator records the actual notebook/workflow execution results. `--retune` reruns Bobby's duration-inclusive forest search instead of silently reusing its cached grid. Do not transfer random-trained fits or preprocessing to chronological evaluation.

## Authoritative outputs

| Comparison | Authoritative final file | Scope |
| --- | --- | --- |
| Random primary models | [model_comparison_random.csv](results/shared/model_comparison_random.csv) | Constant baseline plus duration-free AP-selected LR, RF and XGBoost |
| Later-record evaluation | [model_comparison_chronological.csv](results/shared/model_comparison_chronological.csv) | Independently tuned duration-free XGBoost only |
| Duration-inclusive diagnostics | [model_comparison_duration_diagnostics.csv](results/shared/model_comparison_duration_diagnostics.csv) | AP-selected LR plus RF duration sensitivity at the AP-selected duration-free settings; missing prediction-export provenance is explicit |
| Bobby's leakage experiment | [leakage_table.csv](results/bobby/leakage_table.csv) and [bootstrap SEs](results/bobby/leakage_bootstrap.csv) | Separate minimum-CV-error fits; do not substitute their scores in the primary model table |
| Contact budgets | [targeting_budget_results.csv](results/bobby/targeting/targeting_budget_results.csv) | Predetermined 5/10/20/30/50% budgets on common random-test scores |

Individual exports remain intact. Canonical tables record source files and selection/protocol information; unavailable metrics stay blank. The old Bobby integrated filename is retained for compatibility where documented by the integration workflow, not as a second competing authority.

Regenerate or verify integration and targeting without fitting:

```bash
python -m src.bobby.integration --check
python -m src.bobby.targeting --check
```

For a separate output location, both accept `--output-dir`. Targeting also accepts `--report-path`. Do not hand-edit canonical numeric tables; correct or regenerate their validated inputs and inspect any discrepancy.

## Shared experimental contracts

- `src/data.py` verifies the exact raw SHA-256 and reads the committed split manifest. `bank_00001` identifies a source record, never a unique customer or predictor.
- `src/experiment.py` loads ordered frames and protocol-specific CV indices. Random folds are committed stratified assignments; chronological folds expand forward within training.
- `src/preprocessing.py` learns scaling/categories only from each fitting partition. The sentinel `pdays=999` is a neutral indicator, not confirmed absence of contact.
- `src/evaluation.py` supplies metrics and prediction exports. Positive means strictly `p > 0.5`, including in confusion counts. AP is recall-weighted precision, not trapezoidal PR-AUC.
- `src/validation.py` checks feature sets, IDs, labels, probabilities, partitions, folds and exports. Such checks cannot certify when every real-world input was recorded.

The executable [developer API examples](reports/developer_framework.md) preserve export-adapter checks without presenting incomplete teammate work as current status.

## Feature and interpretation limits

[Feature definitions](results/shared/feature_sets.json) distinguish `full` (20 inputs, retrospective), `no_duration` (19 inputs, main completed experiments) and `conservative_precall_candidate` (10 inputs, **not trained or evaluated**). The [availability audit](reports/feature_availability.md) covers all 20 original predictors. The existing LR transformer supports full/no-duration features; the candidate needs an appropriate separate transformer and a predefined sensitivity protocol before any future modeling.

Only XGBoost has a completed chronological experiment. Different population prevalence and selected settings complicate cross-protocol AP comparisons. Bootstrap SEs hold fitted models fixed and are not confidence intervals. LR coefficients are conditional regularized associations. RF grouped Gini importance and XGBoost encoded normalized average gain are different quantities. Historical targeting is not causal lift or verified future sales.

## Submission status

The final deadline in the official guidelines is December 16, 2026. Review [FINAL_SUBMISSION_AUDIT.md](FINAL_SUBMISSION_AUDIT.md) for the actual acceptance outcome and remaining submission steps. The course-method mapping is in [course_connections.md](reports/course_connections.md); original member notebooks and reports remain attributed to their authors.
