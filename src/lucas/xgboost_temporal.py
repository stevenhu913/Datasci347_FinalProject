"""DATASCI 347: XGBoost, random benchmarking, and forward-in-time evaluation.

Execute from the team repository root using a new output directory:
    python -m src.lucas.xgboost_temporal --protocol both --output-dir work/lucas-reproduction

The repository's committed manifest, source checksum, fold assignments, and
validation/export APIs remain authoritative. No new partitions are created.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    PrecisionRecallDisplay, RocCurveDisplay, average_precision_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.experiment import load_experiment, export_result
from src.evaluation import evaluate
from src.preprocessing import make_preprocessor
from src.config import ROOT

SEED = 347
MODEL_ID = "xgb_no_duration"
# Deliberately small, reproducible grid; tune exclusively using protocol's TRAIN folds.
PARAMETER_GRID = [
    dict(n_estimators=150, max_depth=2, learning_rate=0.05, min_child_weight=2),
    dict(n_estimators=300, max_depth=2, learning_rate=0.05, min_child_weight=2),
    dict(n_estimators=150, max_depth=4, learning_rate=0.05, min_child_weight=5),
    dict(n_estimators=300, max_depth=3, learning_rate=0.10, min_child_weight=5),
]


def new_pipeline(params: dict) -> Pipeline:
    """New unfitted preprocessing and model for EACH validation fold."""
    estimator = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        random_state=SEED, n_jobs=2, subsample=0.85,
        colsample_bytree=0.85, reg_lambda=1.0,
        **params,
    )
    return Pipeline([
        ("preprocess", make_preprocessor(include_duration=False)),
        ("model", estimator),
    ])


def ensure_forward_only(experiment: dict) -> None:
    """Require source-order held-out later records and expanding-window CV."""
    assert experiment["protocol"] == "chronological"
    assert experiment["feature_set"] == "no_duration"
    assert experiment["train_positions"].max() < experiment["test_positions"].min()
    for train, validation in experiment["cv"]:
        assert len(train) and len(validation)
        assert train.max() < validation.min()
        assert np.intersect1d(train, validation).size == 0


def cross_validate(experiment: dict, params: dict) -> pd.DataFrame:
    """Evaluate one configuration on this protocol's sanctioned folds only."""
    X = experiment["X_train"]
    y = experiment["y_train"]
    rows = []
    for fold, (training, validation) in enumerate(experiment["cv"]):
        pipeline = new_pipeline(params)
        pipeline.fit(X.iloc[training], y.iloc[training])
        probability = pipeline.predict_proba(X.iloc[validation])[:, 1]
        outcome = evaluate(y.iloc[validation], probability, threshold=0.5)
        rows.append({
            "fold": fold,
            "classification_error": outcome["classification_error"],
            "average_precision": outcome["average_precision"],
            "roc_auc": outcome["roc_auc"],
            "validation_prevalence": float(y.iloc[validation].mean()),
            "training_prevalence": float(y.iloc[training].mean()),
            "n_validation": int(len(validation)),
        })
    return pd.DataFrame(rows)


def choose_configuration(experiment: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    rows = []
    folds_by_candidate = []
    for candidate, params in enumerate(PARAMETER_GRID):
        folds = cross_validate(experiment, params)
        folds_by_candidate.append(folds)
        rows.append({
            "candidate": candidate,
            **params,
            "mean_cv_ap": float(folds.average_precision.mean()),
            "sd_cv_ap": float(folds.average_precision.std(ddof=1)),
            "mean_cv_error": float(folds.classification_error.mean()),
        })
        print(f" {experiment['protocol']}: grid {candidate+1}/{len(PARAMETER_GRID)}; "
              f"mean validation AP={rows[-1]['mean_cv_ap']:.4f}", flush=True)
    trials = pd.DataFrame(rows)
    # Fixed ordering resolves exact ties without looking at the held-out test set.
    winner = int(trials.mean_cv_ap.to_numpy().argmax())
    return PARAMETER_GRID[winner].copy(), folds_by_candidate[winner], trials


def plot_predictions(y, probability, folder: Path, name: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    PrecisionRecallDisplay.from_predictions(y, probability, ax=ax, name="XGBoost")
    ax.axhline(float(np.mean(y)), ls="--", color="gray", label="Test prevalence")
    ax.set_title(f"Precision–recall: {name}")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(folder / "precision_recall.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    RocCurveDisplay.from_predictions(y, probability, ax=ax, name="XGBoost")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    ax.set_title(f"ROC: {name}")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(folder / "roc.png", dpi=160)
    plt.close(fig)


def plot_later_period_chunks(y, probability, folder: Path) -> pd.DataFrame:
    """Descriptive consecutive *test* chunks; no model/tuning selection from them."""
    records = []
    for i, idx in enumerate(np.array_split(np.arange(len(y)), 5)):
        labels = np.asarray(y)[idx]
        score = np.asarray(probability)[idx]
        records.append({
            "period": i + 1,
            "n": len(idx),
            "prevalence": float(labels.mean()),
            "average_precision": float(average_precision_score(labels, score)),
            "roc_auc": float(roc_auc_score(labels, score)) if len(np.unique(labels)) == 2 else np.nan,
        })
    chunks = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(chunks.period, chunks.average_precision, "o-", label="XGBoost average precision")
    ax.plot(chunks.period, chunks.prevalence, "s--", label="Observed subscription rate")
    ax.set(xlabel="Successive fifth of held-out records (NOT calendar months)",
           ylabel="Proportion / average precision", title="Variation within later held-out period",
           xticks=chunks.period)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "later_test_chunks.png", dpi=160)
    plt.close(fig)
    chunks.to_csv(folder / "later_test_chunks.csv", index=False)
    return chunks


def plot_importances(model, folder: Path) -> None:
    try:
        columns = model.named_steps["preprocess"].get_feature_names_out()
        values = model.named_steps["model"].feature_importances_
        ranked = pd.DataFrame({"encoded_feature": columns, "importance": values})
        ranked = ranked.sort_values("importance", ascending=False)
        ranked.to_csv(folder / "feature_importance.csv", index=False)
        top = ranked.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.barh(top.encoded_feature, top.importance)
        ax.set(xlabel="XGBoost built-in feature importance (gain-weighted)",
               title="Top encoded predictors (associational only)")
        fig.tight_layout()
        fig.savefig(folder / "feature_importance.png", dpi=160)
        plt.close(fig)
    except (AttributeError, ValueError) as exc:
        (folder / "feature_importance_error.txt").write_text(str(exc), encoding="utf-8")


def run_one(protocol: str, root: Path) -> dict:
    experiment = load_experiment(protocol, "no_duration", n_splits=5)
    if protocol == "chronological":
        ensure_forward_only(experiment)
    assert "duration" not in experiment["X_train"].columns
    assert experiment["X_train"].columns.equals(experiment["X_test"].columns)
    out = root / protocol
    out.mkdir(parents=True, exist_ok=True)
    # Important: export_result refuses overwriting previous predictions.
    expected = out / f"{MODEL_ID}_{protocol}_no_duration_predictions.csv"
    if expected.exists():
        raise FileExistsError(f"Outputs already exist at {expected}. Use --output-dir NEW_DIRECTORY.")

    print(f"{protocol}: training {len(experiment['y_train'])} "
          f"(positive={experiment['y_train'].mean():.3%}); "
          f"test {len(experiment['y_test'])} "
          f"(positive={experiment['y_test'].mean():.3%})", flush=True)
    selected, folds, grid = choose_configuration(experiment)
    grid.to_csv(out / "grid_search.csv", index=False)
    folds.to_csv(out / "selected_cv_folds.csv", index=False)
    model = new_pipeline(selected)
    model.fit(experiment["X_train"], experiment["y_train"])
    complete_params = {**selected, "subsample": 0.85, "colsample_bytree": 0.85,
                       "reg_lambda": 1.0, "random_state": SEED, "selection_metric": "mean_forward_cv_ap" if protocol == "chronological" else "mean_stratified_cv_ap"}
    predictions, result = export_result(
        experiment, model, folds, model_id=MODEL_ID,
        model_name="XGBoost (chronological validation)" if protocol == "chronological" else "XGBoost (random benchmark)",
        selected_hyperparameters=complete_params, output_directory=out, threshold=0.5,
    )
    labels = predictions.true_label.to_numpy()
    probs = predictions.predicted_probability.to_numpy()
    plot_predictions(labels, probs, out, protocol)
    plot_importances(model, out)
    if protocol == "chronological":
        plot_later_period_chunks(labels, probs, out)
    metrics = result.iloc[0].to_dict()
    summary = {
        "protocol": protocol,
        "selected_params": complete_params,
        "n_train": len(experiment["y_train"]),
        "n_test": len(experiment["y_test"]),
        "train_positive_rate": float(experiment["y_train"].mean()),
        "test_positive_rate": float(experiment["y_test"].mean()),
        "test_average_precision": float(metrics["average_precision"]),
        "test_roc_auc": float(metrics["roc_auc"]),
        "test_precision": float(metrics["precision"]),
        "test_recall": float(metrics["recall"]),
        "test_f1": float(metrics["f1"]),
        "test_error": float(metrics["test_classification_error"]),
        "mean_validation_average_precision": float(folds.average_precision.mean()),
        "output_dir": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def make_report(results: dict, root: Path) -> None:
    p = root / "REPORT_AFTER_RUNNING.md"
    lines = [
        "# XGBoost and Temporal Generalization — measured results",
        "", "All metrics below are computed by the checked-out team code and original dataset.",
        "Feature set: `no_duration` (19 inputs; not guaranteed fully pre-call safe).",
        "All tuning was performed on the respective training partition only.",
        "No predictions from random-split models are used to tune chronological models.", "",
        "| Protocol | Training prevalence | Test prevalence | Test AP | ROC-AUC | Test classification error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} | {r['train_positive_rate']:.3%} | {r['test_positive_rate']:.3%} | {r['test_average_precision']:.4f} | {r['test_roc_auc']:.4f} | {r['test_error']:.3%} |")
    lines.extend(["", "## Interpretation", "",
        "The chronological split evaluates performance on later *records*, not independently identified campaigns or dates.",
        "Different test periods and very different positive-class prevalence mean random and chronological AP scores cannot be compared as if they measured the same test population.",
        "The chronological training period has a much lower subscription rate than the later test period. This shift complicates model calibration and fixed 0.5 decisions.",
        "Look at the held-out ROC/PR curves, selected CV folds, and successive test chunks before drawing conclusions. AP should be compared with the prevalence baseline for its own test set.",
        "The outcomes are observational. Ranking past contacted customers does not measure causal response to additional calls.",
        "Call duration is excluded. Other input availability has not been verified as-of each decision time. Do not claim deployable pre-call predictions.",
        "", "## Reproduction", "", "Run `python -m src.lucas.xgboost_temporal --protocol both --output-dir work/lucas-reproduction` from the repository root. Choose a new output directory for each run; existing prediction exports are protected.",
    ])
    p.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["both", "chronological", "random"], default="both")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "lucas")
    args = parser.parse_args()
    modes = ["chronological", "random"] if args.protocol == "both" else [args.protocol]
    results = {protocol: run_one(protocol, args.output_dir) for protocol in modes}
    make_report(results, args.output_dir)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
