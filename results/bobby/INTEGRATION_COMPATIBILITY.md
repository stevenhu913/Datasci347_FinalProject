# Integrated comparison compatibility file

`model_comparison_random_integrated.csv` remains at its original location for
existing consumers. It is an exact generated copy of the authoritative
`../shared/model_comparison_random.csv`, not a separate comparison or selection
experiment. Run `python -m src.bobby.integration` to regenerate both together.

The canonical random comparison contains the baseline and the three published
duration-free models. AP-selected duration-inclusive diagnostics are separate in
`../shared/model_comparison_duration_diagnostics.csv`. Bobby's independently
CV-classification-error-selected leakage experiment remains in `leakage_table.csv`
and `leakage_bootstrap.csv` with its original model IDs and results.
