"""Offline transcript ablation. No LLM, audio, provider or private cache required."""

from __future__ import annotations

import argparse
import os
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from advoice.legacy.cognitive_extension import bounded_cognitive_extension
from advoice.transcript_sanitization import sanitize_transcript_payload

from .fusion import apply_heads, calibrate, fit_adjustment, pool
from .packets import ORDER, REPO, SEED, digest, save, sha
from .review import review_fold
from .run import measurements, paired

TRAIN_HASH = "17f83973e262316c410637f0a09402ce6be1925b642578cecc0b4c68866ece38"
SOURCE = REPO / "references/speechcare"


def text_features(text):
    words = re.findall(r"[a-záéíóúñü]+|[\u4e00-\u9fff]", text.lower())
    counts = Counter(words)
    n = max(len(words), 1)
    bigrams = list(pairwise(words))
    return [
        np.log(n),
        len(counts) / n,
        sum(v == 1 for v in counts.values()) / n,
        sum(len(w) for w in words) / n,
        max(counts.values(), default=0) / n,
        sum(a == b for a, b in bigrams) / n,
        (len(bigrams) - len(set(bigrams))) / n,
        sum(counts[w] for w in ("uh", "um", "er", "eh", "este", "嗯")) / n,
    ]


def references(x, groups, y, fit, target):
    # Standardize against training controls from the same task and language.
    # No matched reference -> neutral residual and a missingness flag.
    output = np.zeros((len(target), x.shape[1] + 1))
    for group in np.unique(groups[target]):
        mask = groups[target] == group
        controls = fit[(groups[fit] == group) & (y[fit] == 0)]
        if len(controls) < 10:
            output[mask, -1] = 1
            continue
        ref = x[controls]
        sd = ref.std(axis=0)
        output[mask, :-1] = np.clip(
            (x[target[mask]] - ref.mean(axis=0)) / np.where(sd > 1e-8, sd, np.inf),
            -4,
            4,
        )
    return output


def train_and_lock(labels, out):
    if sha(labels) != TRAIN_HASH:
        raise ValueError("Unexpected upstream training label snapshot")
    path = SOURCE / "prepare_protocol_inputs.csv"
    d = pd.read_csv(path, dtype={"uid": str})
    a = pd.read_csv(labels, dtype={"uid": str}).set_index("uid")
    if not d.uid.is_unique or not a.index.is_unique:
        raise ValueError("Duplicate participant")
    train, dev, test = [
        np.flatnonzero(d.reference_partition == s)
        for s in ("train", "validation", "test")
    ]
    if (len(train), len(dev), len(test)) != (1295, 327, 412) or set(
        d.uid.iloc[test]
    ) & set(a.index):
        raise ValueError("Invalid protocol split")
    known = np.r_[train, dev]
    y = np.full(len(d), -1)
    onehot = a.loc[
        d.uid.iloc[known], ["diagnosis_control", "diagnosis_mci", "diagnosis_adrd"]
    ].to_numpy()
    if not np.isin(onehot, [0, 1]).all() or not (onehot.sum(axis=1) == 1).all():
        raise ValueError("Training labels must be one-hot")
    y[known] = onehot.argmax(axis=1)
    text = []
    for row in d.itertuples():
        item = sanitize_transcript_payload(
            {"text": row.transcription, "language": row.language}
        )
        text.append(item["text"] if item["prediction_eligible"] else "")
    text = np.array(text)
    if set(text[known]) & set(text[test]) - {""}:
        raise ValueError("Repeated transcript across split")
    tasks = d.task.str.split(" (", regex=False).str[0]
    groups = (tasks + "|" + d.language).to_numpy()
    x = np.array([text_features(t) for t in text])
    review = np.zeros((len(d), 7))
    z = np.zeros((len(d), x.shape[1] + 1))
    for i, j in StratifiedKFold(5, shuffle=True, random_state=SEED).split(
        train, y[train]
    ):
        review[train[j]], _ = review_fold(text, groups, y, train[i], train[j])
        z[train[j]] = references(x, groups, y, train[i], train[j])
    eval_idx = np.r_[dev, test]
    review[eval_idx], traces = review_fold(text, groups, y, train, eval_idx)
    z[eval_idx] = references(x, groups, y, train, eval_idx)

    def lr():
        return LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")

    def predict(model, features):
        return model.fit(features[train], y[train]).predict_proba(features[eval_idx])

    predictions = {
        "context_only": predict(
            make_pipeline(OneHotEncoder(handle_unknown="ignore"), lr()), groups[:, None]
        ),
        "lexical": predict(make_pipeline(StandardScaler(), lr()), x),
        "text": predict(
            make_pipeline(
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                    max_features=40000,
                ),
                lr(),
            ),
            text,
        ),
        "review_evidence": predict(
            make_pipeline(StandardScaler(), lr()), np.column_stack([x, z, review])
        ),
        "task_evidence": predict(
            make_pipeline(StandardScaler(), lr()), np.column_stack([x, z])
        ),
    }

    def split(k):
        return np.split(predictions[k], [len(dev)])

    b, bt = split("text")
    e, et = split("task_evidence")
    names = np.array(ORDER)[y[dev]]
    w = calibrate(names, b, e, ORDER, ORDER, [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1])
    adjust, receipt = fit_adjustment(names, b, e, np.ones(len(dev), bool), ORDER, ORDER)
    control, joint = adjust(bt, et, np.ones(len(test), bool))
    enhanced, enhanced_test = split("review_evidence")
    review_adjust, review_receipt = fit_adjustment(
        names, b, enhanced, np.ones(len(dev), bool), ORDER, ORDER
    )
    _, review_joint = review_adjust(bt, enhanced_test, np.ones(len(test), bool))
    review_joint[review[test, 0] == 0] = joint[review[test, 0] == 0]
    locked = {k: v[len(dev) :] for k, v in predictions.items()}
    locked.update(
        global_pool=pool(bt, et, w["global"]),
        heads=apply_heads(bt, et, w),
        control=control,
        joint=joint,
        review_joint=review_joint,
    )
    # Fixed retrospective readout, using only released predictions and no outcomes.
    files = {}
    for arm, suffix in [
        ("released_mhubert", ""),
        ("released_adjusted", "_after_bias_mitigation"),
    ]:
        table = SOURCE / f"released_outputs/mhubert_test_predictions{suffix}.csv"
        files[arm] = sha(table)
        ref = pd.read_csv(
            table, dtype={"uid": str}, usecols=["uid", "C", "MCI", "ADRD"]
        ).set_index("uid")
        if not ref.index.is_unique or set(ref.index) != set(d.uid.iloc[test]):
            raise ValueError("Reference ID mismatch")
        prob = ref.loc[d.uid.iloc[test], ["C", "MCI", "ADRD"]].to_numpy()
        if (
            not np.isfinite(prob).all()
            or (prob < 0).any()
            or not np.allclose(prob.sum(axis=1), 1)
        ):
            raise ValueError("Invalid released probabilities")
        locked[arm] = prob / prob.sum(axis=1, keepdims=True)
        for k in ("control", "joint", "review_joint"):
            locked[arm + "_" + k] = bounded_cognitive_extension(
                prob, locked[k], cognitive_weight=0.20
            )
    record = {
        "ids": d.uid.iloc[test].tolist(),
        "predictions": {k: v.tolist() for k, v in locked.items()},
        "code": sha(__file__),
        "reference_hashes": files,
        "fusion_code": sha(Path(__file__).with_name("fusion.py")),
        "inputs": sha(path),
        "labels": sha(labels),
        "weights": w,
        "calibration": receipt,
        "review_calibration": review_receipt,
        "review_code": sha(Path(__file__).with_name("review.py")),
        "review_traces": traces[len(dev) :],
    }
    lock = out / "private/transcript_lock.json"
    if lock.exists():
        raise FileExistsError("Use a fresh output directory")
    save(lock, record)
    return record, tasks.iloc[test].to_numpy(), d.language.iloc[test].to_numpy()


def evaluate(labels, out):
    record, tasks, language = train_and_lock(labels, out)
    # Access published outcomes only after writing the immutable prediction set.
    path = SOURCE / "released_outputs/mhubert_test_predictions.csv"
    ref = pd.read_csv(path, dtype={"uid": str}, usecols=["uid", "label"]).set_index(
        "uid"
    )
    if not ref.index.is_unique or set(ref.index) != set(record["ids"]):
        raise ValueError("Official reference IDs differ")
    ref = ref.loc[record["ids"]]
    y = np.array(ORDER)[ref.label.to_numpy(int)]
    arms = {k: np.asarray(p) for k, p in record["predictions"].items()}

    groups = {"all": np.ones(len(y), bool)}
    for key, values in (("task", tasks), ("language", language)):
        for name in sorted(set(values)):
            if (values == name).sum() >= 30:
                groups[f"{key}_{name}"] = values == name
    metrics = {
        key: {
            arm: measurements(y[mask], p[mask], ORDER, ORDER) for arm, p in arms.items()
        }
        for key, mask in groups.items()
    }
    pairs = {
        f"{k}_vs_{v}": paired(y, arms[k], arms[v], ORDER, ORDER)
        for k, v in [
            ("review_joint", "joint"),
            ("review_joint", "control"),
            ("released_adjusted_review_joint", "released_adjusted_joint"),
            ("released_mhubert_review_joint", "released_mhubert_joint"),
            ("joint", "control"),
            ("joint", "text"),
            ("heads", "text"),
            ("global_pool", "text"),
            ("task_evidence", "lexical"),
            ("joint", "released_mhubert"),
            ("released_mhubert_joint", "released_mhubert"),
            ("released_mhubert_joint", "released_mhubert_control"),
            ("released_adjusted_joint", "released_adjusted"),
            ("released_adjusted_joint", "released_adjusted_control"),
        ]
    }
    result = {
        "scope": "Retrospective PREPARE transcript ablation, no LLM or acoustic training",
        "lock": digest(record),
        "review_actions": dict(
            Counter(action for t in record["review_traces"] for action in t["actions"])
        ),
        "weights": record["weights"],
        "metrics": metrics,
        "paired": pairs,
    }
    save(out / "results.json", result)
    for k, m in metrics["all"].items():
        print(k, m["n"], m["accuracy"], m["macro_f1"], m["macro_auroc"])


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.train_labels, args.output)


if __name__ == "__main__":
    main()
