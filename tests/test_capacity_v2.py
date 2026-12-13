import json

import numpy as np
import pandas as pd
import pytest

from advoice.capacity import run as r
from advoice.capacity.fusion import apply_heads, calibrate, embeddings, stack


def test_conditional_and_identity():
    base = np.array([[0.4, 0.4, 0.2], [0.4, 0.4, 0.2], [0.4, 0.4, 0.2]])
    agent = np.array([[0.99, 0.005, 0.005], [0.01, 0.01, 0.98], [0.01, 0.98, 0.01]])
    y = np.array(r.legacy.ORDER)
    w = calibrate(y, base, agent, tuple(y), tuple(y), [0, 0.5, 1])
    assert w["impairment"] == 1 and w["subtype"] == 0
    p = apply_heads(base, agent, w)
    np.testing.assert_allclose(p[:, 0], agent[:, 0])
    np.testing.assert_allclose(p[:, 1] / p[:, 2], 2)
    np.testing.assert_array_equal(apply_heads(base, base, w), base)
    np.testing.assert_array_equal(r.pool(base, agent, 0), base)
    assert r.pool(np.array([[0.3, 0, 0.7]]), np.array([[0.9, 0, 0.1]]), 0.5)[0, 1] == 0


def test_id_and_fold_guard(tmp_path):
    p = tmp_path / "a.npz"
    np.savez(p, subject_ids=["b", "a"], embeddings=[[2], [1]])
    assert embeddings({"x": p}, ["a", "b"])[0]["x"].tolist() == [[1], [2]]
    with pytest.raises(ValueError):
        embeddings({"x": p}, ["a", "c"])
    with pytest.raises(ValueError, match="leaked"):
        stack({}, [], np.array([1]), np.array([1]), [])


@pytest.mark.parametrize(
    "ds", ["PREPARE_DrivenData", "PROCESS_2", "TAUKADIAL", "NCMMSC2021_AD"]
)
def test_pipeline(tmp_path, monkeypatch, ds):
    classes = r.load_all(ds)["dataset"]["labels"]
    monkeypatch.setattr(r, "ROOT", tmp_path)
    monkeypatch.setattr(r, "OUT", tmp_path / "run")
    monkeypatch.setattr(r.legacy, "ART", tmp_path)
    src = tmp_path / ds
    src.mkdir()
    folder = tmp_path / "data_audit/full_manifests" / ds
    folder.mkdir(parents=True)
    n = 36
    ids = [f"person{i}" for i in range(n)]
    data = pd.DataFrame(
        {
            "subject_id": ids,
            "case_id": [f"rec{i}" for i in range(n)],
            "audio_sha256": [f"hash{i}" for i in range(n)],
            "task_type": "story",
            "language": "en",
            "split": ["train"] * 30 + ["test"] * 6,
            "label": classes * (36 // len(classes)),
        }
    )
    data.to_csv(folder / "manifest.csv", index=False)
    data.to_csv(src / "analysis_manifest.csv", index=False)
    data[["subject_id", "case_id"]].assign(text="synthetic test").to_csv(
        src / "recording_transcripts.csv", index=False
    )
    pd.DataFrame(
        {
            "subject_id": ids,
            "dataset_id": ds,
            "language": "en",
            "duration_sec": 30,
            "audio_reliability": 1.0,
            "silence_fraction": np.linspace(0.1, 0.8, n),
            "long_pause_rate_min": np.arange(n),
        }
    ).to_csv(src / "subject_features.csv", index=False)
    path = src / "example.npz"
    np.savez(path, subject_ids=ids, embeddings=np.arange(2 * n).reshape(n, 2))
    r.prepare(ds, {"audio": path} if ds == "PREPARE_DrivenData" else {}, True)
    freeze, cases, skills = r.load_frozen(ds)
    assert freeze["agent_calibration_n"] == 30
    monkeypatch.setattr(r, "OpenAI", lambda **kw: pytest.fail("network"))
    with pytest.raises(ValueError, match="cache"):
        r.score(ds)
    for row in cases:
        assert (
            row["valid_ids"]
            and row["subject_id"] not in r.request_text(row, "framework", skills)[1]
        )
        for model in r.MODELS:
            for arm in (
                ["framework", "direct"] if row["split"] == "test" else ["framework"]
            ):
                path, key = r.event_path(row, model, arm, skills)
                value = {
                    "probabilities": [0.6, 0.3, 0.1]
                    if len(classes) == 3
                    else [0.6, 0.4, 0.0],
                    "support_ids": row["valid_ids"][:1] if arm == "framework" else [],
                    "counter_ids": [],
                    "sufficiency": "limited",
                }
                event = {
                    "dataset": ds,
                    "case_id": row["case_id"],
                    "split": row["split"],
                    "arm": arm,
                    "requested_model": model,
                    "returned_model": model,
                    "request_hash": key,
                    "response_status": "completed",
                    "raw_output": json.dumps(value),
                    "output": value,
                    "status": "ok",
                }
                if model == r.MODELS[0] and row["development_label"] == classes[-1]:
                    event.update(
                        status="failed",
                        response_status="incomplete",
                        error_type="ValueError",
                        raw_output="",
                    )
                    del event["output"]
                r.legacy.save(path, event)
    r.score(ds, lock_only=True)
    assert not (r.OUT / ds / "results.json").exists()
    if ds == "PREPARE_DrivenData":
        assert (r.OUT / ds / "private/fold_final/S_stack.json").exists()
    with monkeypatch.context() as no_refit:
        no_refit.setattr(
            r, "fit_adjustment", lambda *a: pytest.fail("unexpected refit")
        )
        no_refit.setattr(r, "cached", lambda *a: pytest.fail("unexpected inference"))
        r.evaluate_locked(ds)
    lock = r.OUT / ds / "private/locked_predictions.json"
    original = lock.read_bytes()
    broken = json.loads(original)
    broken["rows"].pop()
    r.legacy.save(lock, broken)
    with pytest.raises(ValueError, match="integrity"):
        r.evaluate_locked(ds)
    lock.write_bytes(original)
    result = json.loads((r.OUT / ds / "results.json").read_text())
    assert len(result["metrics"]) == (30 if len(classes) == 3 else 27)
    assert len(result["native_diagnostic_only"]) == 12
    assert len(result["common_valid_paired_diagnostic_only"]) == 6
    settings = json.loads((r.OUT / ds / "calibrators.json").read_text())
    assert len({c["shared_weight"] for c in settings.values()}) == 1
    assert not settings[r.MODELS[0]]["adjustment"]["joint_enabled"]
    assert settings[r.MODELS[1]]["adjustment"]["joint_enabled"]
    assert not settings[r.MODELS[0]]["gate"]["enabled"]
    pred = json.loads((r.OUT / ds / "private/locked_predictions.json").read_text())[
        "rows"
    ]
    lookup = {(a["case_id"], a["arm"]): a for a in pred if a["model"] == r.MODELS[0]}
    for (cid, arm), a in lookup.items():
        if arm in {"J", "G"}:
            assert (
                a["fallback"]
                and a["probabilities"] == lookup[cid, "S0"]["probabilities"]
            )
    event["request_hash"] = "bad"
    r.legacy.save(path, event)
    with pytest.raises(ValueError, match="identity"):
        r.score(ds)


def test_matched_adjustment_fallback():
    from advoice.capacity.fusion import fit_adjustment

    y = np.array(["HC", "AD"] * 10)
    base = np.tile([0.5, 0, 0.5], (20, 1))
    agent = np.tile([[0.9, 0, 0.1], [0.2, 0, 0.8]], (10, 1))
    predict, _ = fit_adjustment(
        y, base, agent, [True] * 20, r.legacy.ORDER, ("HC", "AD")
    )
    s, j = predict(base[:2], agent[:2], [True, False])
    assert j[0, 0] > s[0, 0]
    assert (j[:, 1] == 0).all()
    np.testing.assert_array_equal(j[1], s[1])


def test_local_abstention(monkeypatch, tmp_path):
    monkeypatch.setattr(r, "OUT", tmp_path)
    monkeypatch.setattr(r, "OpenAI", lambda **kw: pytest.fail("network"))
    record = {
        "case_id": "x",
        "dataset": "IAEAV",
        "order": r.legacy.ORDER,
        "split": "test",
        "packet": {},
        "valid_ids": [],
    }
    event = r.call_one(record, "model", "framework", {})
    assert event["error_type"] == "NoCitableEvidence"
    assert r.cached(record, "model", "framework", {}) == event


def test_bad_cache_or_contradiction():
    event = {
        "requested_model": "m",
        "error_type": "BadRequestError",
        "http_status": 400,
    }
    assert not r.is_model_failure(event)
    value = {
        "probabilities": [0.2, 0.3, 0.5],
        "support_ids": ["e1"],
        "counter_ids": ["e1"],
        "sufficiency": "limited",
    }
    with pytest.raises(ValueError, match="Contradictory"):
        r.validate(value, "framework", ["e1"], r.legacy.ORDER, r.legacy.ORDER)


def test_review_routing_and_noninterference():
    from advoice.capacity.local import references
    from advoice.capacity.review import review_fold

    text = np.array(["one two three four five five"] * 13)
    groups = np.array(["Sentence Reading|en"] * 12 + ["Other|en"])
    y = np.zeros(13, int)
    fit, target = np.arange(10), np.arange(10, 13)
    x = np.arange(26).reshape(13, 2)
    a, receipts = review_fold(text, groups, y, fit, target)
    z = references(x, groups, y, fit, target)
    y[target] = 2
    b, _ = review_fold(text, groups, y, fit, target)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(z, references(x, groups, y, fit, target))
    assert receipts[0]["actions"] == ["bigram_coverage", "recheck_repetition"]
    assert receipts[0]["repeat_end_offsets"] == [5]
    assert not a[2].any()
    with pytest.raises(ValueError, match="overlaps"):
        review_fold(text, groups, y, fit, fit)


def test_development_gate_perfect_and_unavailable():
    names = ("HC", "MCI", "AD")
    y = np.array(names * 30)
    raw = np.full((90, 3), 1 / 3)
    p = np.tile(0.01 + 0.97 * np.eye(3), (30, 1))
    folds = np.repeat(np.arange(5), 18)
    args = (folds, names, names, [1, 0.5, 2])
    assert r.development_gate(y, raw, p, np.ones(90, bool), *args)["enabled"]
    assert not r.development_gate(y, raw, p, np.zeros(90, bool), *args)["enabled"]
    assert not r.development_gate(y, raw, raw, np.ones(90, bool), *args)["enabled"]
