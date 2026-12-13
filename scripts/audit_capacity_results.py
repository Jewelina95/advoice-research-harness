"""Recompute descriptive checks from the supplied aggregate-only review directory."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score


def audit(folder):
    aggregate = folder / "aggregate_results"
    m = pd.read_csv(aggregate / "combined_metrics.csv")
    weights = pd.read_csv(aggregate / "all_calibrators.csv").set_index(
        ["dataset", "model"]
    )
    native = pd.read_csv(folder / "agent_native_vs_fallback.csv")
    common = native.query(
        "agent_arm=='E' and policy=='native_common_valid_cases'"
    ).set_index(["dataset", "model"])
    table = m.pivot(index=["dataset", "model"], columns="arm", values="accuracy")
    if table.isna().any().any() or not table.index.equals(weights.sort_index().index):
        raise ValueError("Incomplete comparison")
    scores = table.join(weights).join(
        common[["n_scored", "accuracy", "macro_f1", "fallback"]].add_prefix("common_E_")
    )
    scores["delta_C_S_pp"] = 100 * (scores.C - scores.S)
    scores["delta_E_B_pp"] = 100 * (scores.E - scores.B)
    if (
        scores.loc[scores.agent_logit_weight.eq(0), "delta_C_S_pp"].abs() > 1e-10
    ).any():
        raise ValueError("Zero-weight arm differs from reference")
    print(scores.round(4).to_string())
    bridge = json.loads((folder / "prepare_bridge_results.json").read_text())
    for row in bridge["rows"]:
        matrix = np.array(row["confusion_matrix"])
        if matrix.sum() != row["n"] or not np.isclose(
            matrix.trace() / matrix.sum(), row["accuracy"]
        ):
            raise ValueError("Invalid confusion matrix")
        print(
            row["arm"],
            row["model"],
            "predicted HC/MCI/AD",
            matrix.sum(axis=0).tolist(),
            "correct",
            matrix.diagonal().tolist(),
        )
    # Evaluation-only reference. No outcome or subject-level record enters training.
    ref = (
        Path(__file__).resolve().parents[1]
        / "references/speechcare/released_outputs/mhubert_test_predictions.csv"
    )
    data = pd.read_csv(
        ref, usecols=["uid", "label", "predicted label", "C", "MCI", "ADRD"]
    )
    p = data[["C", "MCI", "ADRD"]].to_numpy()
    pred = p.argmax(axis=1)
    if not data.uid.is_unique or not np.array_equal(pred, data["predicted label"]):
        raise ValueError("Released predictions disagree with class order")
    print(
        "Released mHuBERT n, accuracy, macro F1, macro AUROC",
        len(data),
        np.mean(pred == data.label),
        f1_score(data.label, pred, average="macro"),
        roc_auc_score(data.label, p, multi_class="ovr"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
