"""
Experimental runner module for 60 systematic evaluations across 4 label proportions and 5 random seeds.
"""

import json
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

from src.models import get_baseline_model, get_self_training_model, get_label_spreading_model
from src.preprocessing import create_semi_supervised_scenario

LABEL_PROPORTIONS = [0.05, 0.10, 0.20, 0.40]
SEEDS = [42, 101, 202, 303, 404]

def run_single_evaluation(
    model_name: str,
    clf: Any,
    X_train: np.ndarray,
    y_train_full: np.ndarray,
    y_semi: np.ndarray,
    labeled_mask: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, Any]:
    """
    Fits model on the appropriate subset and evaluates on test set.
    """
    pseudolabels_added = 0
    n_iterations = 0

    if model_name == "Baseline_LogisticRegression":
        # Baseline trains only on available labeled samples
        clf.fit(X_train[labeled_mask], y_train_full[labeled_mask])
    elif model_name == "SelfTraining":
        clf.fit(X_train, y_semi)
        # Compute how many unlabeled examples received a pseudo-label
        if hasattr(clf, "transduction_"):
            pseudolabels_added = int(np.sum((~labeled_mask) & (clf.transduction_ != -1)))
        if hasattr(clf, "n_iter_"):
            n_iterations = int(clf.n_iter_)
    elif model_name == "LabelSpreading":
        clf.fit(X_train, y_semi)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    y_pred = clf.predict(X_test)

    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_test, y_pred))
    macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    return {
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "confusion_matrix": cm,
        "pseudolabels_added": pseudolabels_added,
        "n_iterations": n_iterations
    }


def run_full_benchmark(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_proportions: List[float] = LABEL_PROPORTIONS,
    seeds: List[int] = SEEDS,
    ls_kernel: str = 'knn',
    ls_neighbors: int = 7,
    ls_alpha: float = 0.8,
    st_threshold: float = 0.75
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Executes the 60 experiments: 4 label proportions x 5 random seeds x 3 methods.
    
    Returns
    -------
    detailed_df : pd.DataFrame
        60 rows of individual run metrics.
    summary_df : pd.DataFrame
        Aggregated mean and std per method and proportion.
    confusion_matrices_dict : Dict[str, Any]
        Saved confusion matrices for 5% and 40% scenarios.
    """
    records = []
    cm_records = {}

    for prop in label_proportions:
        prop_pct = int(round(prop * 100))
        for seed in seeds:
            # Generate identical semi-supervised partition for all three models
            y_semi, labeled_mask = create_semi_supervised_scenario(
                y_train=y_train, labeled_ratio=prop, random_state=seed
            )
            n_labeled = int(np.sum(labeled_mask))
            n_unlabeled = int(len(y_train) - n_labeled)

            models = {
                "Baseline_LogisticRegression": get_baseline_model(random_state=seed),
                "SelfTraining": get_self_training_model(
                    threshold=st_threshold, max_iter=10, random_state=seed
                ),
                "LabelSpreading": get_label_spreading_model(
                    kernel=ls_kernel, n_neighbors=ls_neighbors, alpha=ls_alpha, max_iter=50
                )
            }

            for model_name, model_inst in models.items():
                eval_res = run_single_evaluation(
                    model_name=model_name,
                    clf=model_inst,
                    X_train=X_train,
                    y_train_full=y_train,
                    y_semi=y_semi,
                    labeled_mask=labeled_mask,
                    X_test=X_test,
                    y_test=y_test
                )

                rec = {
                    "proportion": prop,
                    "proportion_pct": prop_pct,
                    "seed": seed,
                    "model": model_name,
                    "n_labeled": n_labeled,
                    "n_unlabeled": n_unlabeled,
                    "balanced_accuracy": eval_res["balanced_accuracy"],
                    "macro_f1": eval_res["macro_f1"],
                    "accuracy": eval_res["accuracy"],
                    "macro_precision": eval_res["macro_precision"],
                    "macro_recall": eval_res["macro_recall"],
                    "pseudolabels_added": eval_res["pseudolabels_added"],
                    "n_iterations": eval_res["n_iterations"]
                }
                records.append(rec)

                # Store confusion matrix for 5% and 40% (focusing on seed 42 or averaged)
                key = f"{model_name}_prop{prop_pct}_seed{seed}"
                if prop_pct in [5, 40]:
                    cm_records[key] = {
                        "model": model_name,
                        "proportion_pct": prop_pct,
                        "seed": seed,
                        "confusion_matrix": eval_res["confusion_matrix"]
                    }

    detailed_df = pd.DataFrame(records)

    # Calculate summary aggregations (mean and std)
    summary_df = (
        detailed_df.groupby(["model", "proportion_pct"])
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_acc_mean=("balanced_accuracy", "mean"),
            balanced_acc_std=("balanced_accuracy", "std"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            pseudolabels_mean=("pseudolabels_added", "mean"),
            pseudolabels_std=("pseudolabels_added", "std")
        )
        .reset_index()
    )

    return detailed_df, summary_df, cm_records
