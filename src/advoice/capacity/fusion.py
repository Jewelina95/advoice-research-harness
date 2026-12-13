"""OOF stacking and development-only conditional fusion for static packets."""

from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .packets import SEED, save, sha


def embeddings(paths, subjects):
    matrices, hashes = {}, {}
    for key, path in paths.items():
        path = Path(path)
        hashes[key] = sha(path)
        with np.load(path, allow_pickle=False) as archive:
            ids = archive["subject_ids"].astype(str).tolist()
            values = np.asarray(archive["embeddings"], dtype=float)
        if (
            len(ids) != len(set(ids))
            or set(ids) != set(subjects)
            or values.ndim != 2
            or len(values) != len(ids)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid or unaligned embedding branch")
        index = {s: i for i, s in enumerate(ids)}
        matrices[key] = values[[index[s] for s in subjects]]
    return matrices, hashes


def stack(branches, labels, fit, target, order, model_path=None):
    """Only subject-local inputs here. Label-derived state references stay outside inner CV."""

    def model(c):
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=c, max_iter=3000),
        )

    if set(fit) & set(target):
        raise ValueError("Outer target leaked into training")
    y = np.array([order.index(labels[i]) for i in fit])
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or min(counts) < 2:
        raise ValueError("Insufficient inner fold support")
    folds = list(
        StratifiedKFold(min(5, min(counts)), shuffle=True, random_state=SEED).split(
            fit, y
        )
    )
    train, test = [], []

    def export(pipe):
        imp, scale, lr = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[2][1]
        keep = np.isfinite(imp.statistics_)
        return {
            "keep": np.flatnonzero(keep).tolist(),
            "median": imp.statistics_[keep].tolist(),
            "center": scale.mean_.tolist(),
            "scale": scale.scale_.tolist(),
            "coef": lr.coef_.tolist(),
            "intercept": lr.intercept_.tolist(),
            "class_indices": lr.classes_.tolist(),
        }

    fitted = {}
    for name, x in branches.items():
        oof = np.empty((len(fit), len(classes)))
        for a, b in folds:
            oof[b] = model(0.05).fit(x[fit[a]], y[a]).predict_proba(x[fit[b]])
        train.append(oof)
        branch = model(0.05).fit(x[fit], y)
        test.append(branch.predict_proba(x[target]))
        if model_path:
            fitted[name] = export(branch)

    def logits(parts):
        return np.log(np.clip(np.hstack(parts), 1e-6, 1))

    result = np.zeros((len(target), len(order)))
    meta = model(0.1).fit(logits(train), y)
    result[:, classes] = meta.predict_proba(logits(test))
    if model_path:
        save(
            model_path,
            {
                "order": order,
                "branch_order": list(branches),
                "branches": fitted,
                "meta": export(meta),
                "clip_min": 1e-6,
            },
        )
    return result


def power(p, temperature):
    x = np.asarray(p, dtype=float) ** (1 / temperature)
    return x / x.sum(axis=-1, keepdims=True)


def pool(base, agent, alpha):
    if alpha == 0:
        return base.copy()
    if alpha == 1:
        return agent.copy()
    z = (1 - alpha) * np.log(np.maximum(base, 1e-12)) + alpha * np.log(
        np.maximum(agent, 1e-12)
    )
    p = np.where((base == 0) & (agent == 0), 0.0, np.exp(z))
    return np.where((base == agent).all(axis=-1, keepdims=True), base, power(p, 1))


def loss(y, p, order):
    return float(
        -np.log(
            np.maximum(p[np.arange(len(y)), [order.index(c) for c in y]], 1e-12)
        ).mean()
    )


def conditional(p):
    mass = p[:, 1:].sum(axis=1)
    ad = np.divide(p[:, 2], mass, out=np.full_like(mass, 0.5), where=mass > 0)
    return np.column_stack([p[:, 0], mass]), np.column_stack([1 - ad, ad])


def calibrate(y, base, agent, order, classes, grid):
    def weight(labels, b, a, names):
        return min(
            grid, key=lambda w: (loss(labels, pool(b, a, w), names) + 0.005 * w * w, w)
        )

    params = {"global": weight(y, base, agent, order)}
    if tuple(order) == ("HC", "MCI", "AD") and len(classes) == 3:
        b, a = conditional(base), conditional(agent)
        mask = y != "HC"
        # An agent assigning zero impairment mass provides no subtype information.
        missing = agent[:, 1:].sum(axis=1) == 0
        a[1][missing] = b[1][missing]
        params["impairment"] = weight(np.where(mask, 1, 0), b[0], a[0], (0, 1))
        params["subtype"] = weight(y[mask], b[1][mask], a[1][mask], ("MCI", "AD"))
    return params


def apply_heads(base, agent, weights):
    if "impairment" not in weights:
        return pool(base, agent, weights["global"])
    if weights["impairment"] == weights["subtype"] == 0:
        return base.copy()
    b, a = conditional(base), conditional(agent)
    missing = agent[:, 1:].sum(axis=1) == 0
    a[1][missing] = b[1][missing]
    risk = pool(b[0], a[0], weights["impairment"])
    subtype = pool(b[1], a[1], weights["subtype"])
    p = np.column_stack([risk[:, 0], risk[:, 1:] * subtype])
    return np.where((base == agent).all(axis=1, keepdims=True), base, p)


def fit_adjustment(y, base, agent, valid, order, classes):
    """Two matched regressions on full OOF data. No test-time feature selection."""
    # The supervised control uses all OOF rows, including failed reviews.
    # Missing reviews are mean-imputed in centered log-ratio space.
    active = [order.index(c) for c in classes]
    target = np.array([order.index(c) for c in y])
    valid = np.asarray(valid, dtype=bool)
    if set(target) != set(active) or valid.shape != target.shape:
        raise ValueError("Invalid supervised development coverage")
    counts = {c: int(np.sum(valid & (target == order.index(c)))) for c in classes}
    supported = all(counts.values())

    def relative(p):
        z = np.log(np.maximum(p[:, active], 1e-6))
        return z - z.mean(axis=1, keepdims=True)

    def inputs(b, a, ok):
        return np.column_stack(
            [relative(b), np.where(np.asarray(ok)[:, None], relative(a) - center, 0.0)]
        )

    center = (
        relative(agent[valid]).mean(axis=0) if valid.any() else np.zeros(len(active))
    )
    x = inputs(base, agent, valid)

    def fit(data):
        return LogisticRegression(C=0.1, max_iter=3000).fit(data, target)

    control = fit(x[:, : len(active)])
    joint = fit(x) if supported else None

    def predict(b, a, ok):
        data = inputs(b, a, ok)
        s, c = np.zeros_like(b), np.zeros_like(b)
        s[:, control.classes_] = control.predict_proba(data[:, : len(active)])
        if joint is None:
            return s, s.copy()
        c[:, joint.classes_] = joint.predict_proba(data)
        return s, np.where(np.asarray(ok)[:, None], c, s)

    receipt = {
        "joint_enabled": supported,
        "valid_per_class": counts,
        "agent_center": center.tolist(),
        "classes": control.classes_.tolist(),
    }
    for key, model in (("control", control), ("joint", joint)):
        if model is None:
            continue
        receipt[key] = {
            "coef": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(),
            "C": 0.1,
        }
    return predict, receipt
