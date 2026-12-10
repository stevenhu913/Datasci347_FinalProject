# Final submission acceptance audit

DATASCI 347 · original experimental audit December 9, 2026; publication status updated December 10, 2026 · submission deadline December 16, 2026.

**Outcome:** the reviewed cleanup was merged into public main through PR #3, and merged-main verification passed. The team explicitly accepted the disclosed exact-replication limitation in the separate leakage forests; the discrepancy remains unresolved and documented. All primary prediction exports and original reported results are preserved. The repository is ready for course submission; the course link has not been submitted on the team’s behalf.

## Revision and preservation

- Starting remote main: `881af0aa8d9e5291271f4259500cd48e50887047`.
- Original review branch: `final-submission-cleanup`; [PR #3](https://github.com/stevenhu913/Datasci347_FinalProject/pull/3) was approved and merged with a standard merge commit, preserving all four cleanup commits.
- Original local checkout was clean on main at `56e90eb766699596db3702b72170595d6f0266c9`; the latest remote was fetched before creating a separate worktree.
- All four authors’ contributions and original history remain intact. Main advanced through a standard merge; raw data, primary prediction exports, provenance and split assignments were not overwritten.
- Implementation revision: `4497b4599e4d3418241758afd5e6b387b74dd1a2`.
- Approved cleanup head: `d56a3334b32c6fd029e917373138e78bc70a02fc`.
- Verified merge commit: `88323a027a07a49a915ea1c05b1c722606537190`; its file tree exactly matches the approved head. All 40 changed files and all four commits were verified as integrated.

## Changes and file inventory

Completed prediction-derived random/chronological comparisons, separated duration diagnostics, and retained historical templates under `results/shared/internal/`. Added deterministic five-budget targeting, two readable figures, and tests. Rewrote the README as the final academic report, linked course concepts and all 20 predictors’ availability, and retained executable developer examples. Added isolated reproduction, pinned-dependency cleanup, portable notebook outputs and lightweight CI.

The original cleanup changed 17 files and added 23; no tracked files were removed or moved. This inventory describes PR #3. Subsequent documentation polish updates the research rationale, pinned-install guidance, checksum location and publication status without altering model fitting, notebooks or numerical artifacts. Detailed machine-readable evidence is in [reproduction_validation.json](reports/reproduction_validation.json).

| Change | File |
| --- | --- |
| Modified | [.gitignore](.gitignore) |
| Modified | [HANDOFF.md](HANDOFF.md) |
| Modified | [README.md](README.md) |
| Modified | [notebooks/andy_random_forest.ipynb](notebooks/andy_random_forest.ipynb) |
| Modified | [notebooks/bobby_leakage.ipynb](notebooks/bobby_leakage.ipynb) |
| Modified | [notebooks/lucas_xgboost_temporal.ipynb](notebooks/lucas_xgboost_temporal.ipynb) |
| Modified | [notebooks/steven_analysis.ipynb](notebooks/steven_analysis.ipynb) |
| Modified | [requirements.txt](requirements.txt) |
| Modified | [results/bobby/model_comparison_random_integrated.csv](results/bobby/model_comparison_random_integrated.csv) |
| Modified | [results/shared/model_comparison_chronological.csv](results/shared/model_comparison_chronological.csv) |
| Modified | [results/shared/model_comparison_random.csv](results/shared/model_comparison_random.csv) |
| Modified | [src/andy/random_forest.py](src/andy/random_forest.py) |
| Modified | [src/bobby/leakage.py](src/bobby/leakage.py) |
| Modified | [src/steven/run.py](src/steven/run.py) |
| Modified | [tests/test_bobby.py](tests/test_bobby.py) |
| Modified | [tests/test_documentation.py](tests/test_documentation.py) |
| Modified | [tests/test_shared.py](tests/test_shared.py) |
| Added | [.github/workflows/verify.yml](.github/workflows/verify.yml) |
| Added | [FINAL_SUBMISSION_AUDIT.md](FINAL_SUBMISSION_AUDIT.md) |
| Added | [reports/course_connections.md](reports/course_connections.md) |
| Added | [reports/developer_framework.md](reports/developer_framework.md) |
| Added | [reports/feature_availability.md](reports/feature_availability.md) |
| Added | [reports/reproduction_validation.json](reports/reproduction_validation.json) |
| Added | [reports/targeting_results.md](reports/targeting_results.md) |
| Added | [results/bobby/INTEGRATION_COMPATIBILITY.md](results/bobby/INTEGRATION_COMPATIBILITY.md) |
| Added | [results/bobby/targeting/analysis_metadata.json](results/bobby/targeting/analysis_metadata.json) |
| Added | [results/bobby/targeting/figures/cumulative_gains.png](results/bobby/targeting/figures/cumulative_gains.png) |
| Added | [results/bobby/targeting/figures/targeting_10_percent.png](results/bobby/targeting/figures/targeting_10_percent.png) |
| Added | [results/bobby/targeting/targeting_budget_results.csv](results/bobby/targeting/targeting_budget_results.csv) |
| Added | [results/shared/internal/README.md](results/shared/internal/README.md) |
| Added | [results/shared/internal/model_comparison_chronological_template.csv](results/shared/internal/model_comparison_chronological_template.csv) |
| Added | [results/shared/internal/model_comparison_random_template.csv](results/shared/internal/model_comparison_random_template.csv) |
| Added | [results/shared/model_comparison_duration_diagnostics.csv](results/shared/model_comparison_duration_diagnostics.csv) |
| Added | [src/bobby/integration.py](src/bobby/integration.py) |
| Added | [src/bobby/targeting.py](src/bobby/targeting.py) |
| Added | [src/reproduce.py](src/reproduce.py) |
| Added | [tests/test_integration_targeting.py](tests/test_integration_targeting.py) |
| Added | [tests/test_notebooks.py](tests/test_notebooks.py) |
| Added | [tests/test_preprocessing.py](tests/test_preprocessing.py) |
| Added | [tests/test_reproduction.py](tests/test_reproduction.py) |

## Tests and actual execution

| Check | Measured result |
| --- | --- |
| Original suite before cleanup | 44 tests passed in 15.050 s |
| Full isolated workflow | Passed in 709.83 s; 77 tests passed in 20.410 s |
| Regenerated artifacts after custom-root/report-path fixes | 80 tests passed in 23.376 s; verification wall time 48.91 s |
| Final source and published artifacts | 80 tests passed in 25.215 s; verification wall time 51.50 s |
| Dependencies | Fresh Python 3.13.1 environment installed all 12 unique pins; `pip check` found no broken requirements |

Tests cover official data identity, fixed splits, CV separation, training-only scaler/category state, sentinel encoding, prediction corruption/alignment, metric/confusion calculations, canonical tables, paired bootstrap recomputation, budget ceilings, label-independent ties, custom-root corruption, report links, notebook integrity and safe reproduction entry points. No tests were weakened to suppress a failing result. Exact presentation-count fixtures are scoped to the original score hashes; they ran without skips for the reproduced primary scores.

The full run independently downloaded the official nested UCI CSV, executed Steven’s real notebook, reran Andy’s 36-setting forest search, both independent XGBoost protocols, and Bobby’s 36-setting duration-inclusive search with `--retune`. It then regenerated comparisons and targeting and ran validation. New portability fixes were subsequently verified against those regenerated scores; they do not change model fitting.

| Full-run step | Seconds | Exit |
| --- | ---: | ---: |
| acquire_data | 2.54 | 0 |
| steven | 52.81 | 0 |
| andy | 285.34 | 0 |
| lucas | 22.06 | 0 |
| bobby | 298.62 | 0 |
| integration | 2.13 | 0 |
| targeting | 2.37 | 0 |
| verification | 43.78 | 0 |

The three display notebooks were also genuinely executed against unchanged published artifacts in a separate clean copy: Andy 1.067 s (6 code cells), Lucas 1.075 s (4), Bobby 0.971 s (11). Steven’s workflow executed 7 code cells. All four saved notebooks retain their figures/tables and have zero error outputs; execution counts were produced by real kernels. Re-execution removed a personal absolute output path and obsolete editor-specific viewer payloads.

Tested environment: macOS 27.3 ARM64, Python 3.13.1, NumPy 2.3.5, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.7.2 and XGBoost 3.4.1. All installed versions and measured checks are recorded in the JSON evidence. Direct pins were retained; only duplicate certifi was removed. GitHub-hosted CI is a separate check; the merged-main receipt below links its completed run.

## Verified numerical results

- 41,188 records; 4,640 subscribers; random train/test 32,950/8,238 with 928 test subscribers.
- Official raw SHA-256: `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`.
- 4,110 inconsistent `pdays=999` records with previous contacts; neutral sentinel semantics retained.
- LR selects `C=1` by CV AP for both input sets. With duration: AUC 0.9311/AP 0.5866; without: 0.7725/0.4252. Previous success coefficient +0.737/odds ratio 2.09 vs failure; contact-count coefficient −0.140 per training SD.

| Primary random model | AUC | AP | Error | TP / FP / FN / TN |
| --- | ---: | ---: | ---: | --- |
| majority | 0.5000 | 0.1126 | 11.26% | 0 / 0 / 928 / 7310 |
| lr_precall | 0.7725 | 0.4252 | 10.34% | 203 / 127 / 725 / 7183 |
| rf_no_duration | 0.7870 | 0.4469 | 10.15% | 226 / 134 / 702 / 7176 |
| xgb_no_duration | 0.7868 | 0.4454 | 10.26% | 212 / 129 / 716 / 7181 |

- Chronological XGBoost: AUC 0.6683, AP 0.4631, TP 188/2,540. Training/test prevalence is 6.37%/30.83%; AP scores across these populations are not directly comparable.
- At 10%, all methods select 824 records: expected random 92.8225 subscribers, LR 383, RF 410, XGBoost 407. RF precision 49.76%, capture 44.18%, lift 4.42×. At 20%, RF captures 578 among 1,648 records.
- All 5/10/20/30/50% budgets use decimal ceiling and probability-descending/row-ID-ascending ordering. Results are historical subscriber concentration, not incremental sales or causal lift.

## Reproduction difference: separate leakage forests

Saved original Bobby predictions, CV selections, confusion counts and 1,000 paired-bootstrap draws validate internally. Original LR error reduction is 1.0439 percentage points (SE 0.2279); RF reduction is 1.7116 (SE 0.2715). These presented values are preserved.

The fresh full run produced the same primary LR/RF/XGBoost scores byte-for-byte. Bobby’s LR threshold labels also match. His separate forests did not exactly replicate: the excluded-duration forest changed 9 threshold labels; the retuned included-duration forest changed 38. CV selected 300 trees/depth 8/leaf size 5 rather than the original leaf size 1. Fresh RF errors were 10.1481% without duration and 8.1573% with it, a 1.9908-point reduction (SE 0.2718).

A supplementary, predefined fixed-configuration audit used the original 300-tree/depth-8/leaf-1 settings, seed 347 and the same training rows, without any test-based selection. It took 3.993 s and gave 8.3394% error versus the original 8.4001%, with 17 changed labels. Thus changed selection alone does not explain all differences. The original run recorded Python 3.13.18 but not a complete platform/build fingerprint; this audit cannot isolate the remaining implementation/environment cause. No result was silently replaced or chosen for favorable test performance. Exact original leakage-forest replication remains unresolved.

## Documentation, security and preservation checks

All local Markdown paths and heading anchors pass automated checks; notebook-relative links were also checked. The final diff was reviewed, including genuine notebook output changes. No raw data, environment directories, cache files, credentials or private-key/token patterns are included in the change set. The only path-pattern match in Python source is a test that rejects personal absolute paths. All original member result files remain byte-for-byte unchanged except the three explicitly replaced comparison/compatibility tables. No model algorithms or primary tuning grids were rewritten.

## Official-rubric assessment

| Criterion (equal weight) | Assessment | Evidence and remaining risk |
| --- | --- | --- |
| DATASCI 347 relevance | Good | LR/L2, shared CV and held-out evaluation, confusion/ranking metrics, trees/bagging/OOB, boosting, bias–variance analysis and paired-bootstrap SEs are used in code and linked in the course mapping. |
| Documentation and repository structure | Good | Required academic sections, canonical artifacts, modular member code, safe reproduction, executed notebooks, 80-test validation and explicit provenance. Exact original leakage-forest replication is a disclosed limitation. |
| Meaningful extensions | Good | Prediction-time availability, selection-metric comparison, sentinel diagnosis, chronological validation and fixed-budget decisions extend basic classifier comparison. Prior work is acknowledged; no algorithmic invention is claimed. |

These are reviewer assessments, not a guarantee of the instructor’s grade. The material remaining concern is the unresolved exact reproduction of Bobby’s forests. Broader research limits include one bank, missing customer IDs/timestamps/as-of snapshots, one holdout per protocol, correlated predictors and no causal/prospective validation. The ten-feature conservative candidate is defined but untrained.

## Final submission checklist

- [x] Latest main fetched before branch creation; all four contributions preserved.
- [x] Completed comparisons and targeting are prediction-validated and reproducible.
- [x] README follows the requested academic organization with a reproduction guide.
- [x] Course-method and all-predictor availability audits are linked.
- [x] Clean environment, full workflows, notebooks, links and expanded tests checked.
- [x] Original versus reproduced leakage values disclosed without overwriting presented results.
- [x] Diff and secret/raw/local-artifact exclusion reviewed.
- [x] Team reviewed and approved PR #3; both pre-merge CI checks passed.
- [x] Team explicitly accepted the leakage-forest replication limitation and authorized the standard merge.
- [x] All 40 changed files, four commits and unchanged numerical artifacts were verified on merged main; all 80 tests and post-merge CI passed.
- [x] Unauthenticated checks returned HTTP 200 for the public repository and final README; main is the public default branch.
- [ ] Submit the repository link by December 16, 2026.

## Merged-main acceptance receipt

The checks below were run against merge commit `88323a027a07a49a915ea1c05b1c722606537190`, after PR #3 merged. They supplement the original experimental audit above.

| Check | Actual outcome |
| --- | --- |
| Merge and history | Standard two-parent merge; all four cleanup commits remain ancestors |
| File integration | All 40 changed files integrated; complete tree equals approved head `d56a3334b32c6fd029e917373138e78bc70a02fc` |
| Full saved-result verification | 80 tests passed in 23.574 s, complete verification 47.13 s |
| Published artifacts | Metric/targeting recomputation passed; published artifacts unchanged and checkout clean after tests |
| Main-branch CI | [Verify published results, run 48470500904](https://github.com/stevenhu913/Datasci347_FinalProject/actions/runs/48470500904): completed successfully |
| Public access | Repository, metadata and main README returned HTTP 200 without authentication; README bytes matched the verified checkout |

The team’s acceptance of the forest limitation is a submission decision, not evidence that the discrepancy has been solved. Original experiment values, the new-run difference and the fixed-configuration check remain disclosed above. No course-platform submission was performed.
