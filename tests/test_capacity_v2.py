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


def test_pipeline(tmp_path, monkeypatch):
    ds = "PREPARE_DrivenData"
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
            "label": list(r.legacy.ORDER) * 12,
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
    r.prepare(ds, {"audio": path}, True)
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
                    "probabilities": [0.6, 0.3, 0.1],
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
                r.legacy.save(path, event)
    r.score(ds)
    result = json.loads((r.OUT / ds / "results.json").read_text())
    assert len(result["metrics"]) == 21
    assert len(result["native_diagnostic_only"]) == 12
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
