import json
from types import SimpleNamespace

import pytest

from advoice.capacity import station as s


def test_local_reviewer_never_receives_labels_or_prior(tmp_path, monkeypatch):
    monkeypatch.setattr(s.r, "OUT", tmp_path)
    row = {
        "dataset": "PROCESS_2",
        "case_id": "c_123",
        "classes": ["HC", "MCI", "AD"],
        "order": ["HC", "MCI", "AD"],
        "split": "development",
        "development_label": "TEST_SECRET",
        "baseline": [0.123456, 0.876544, 0],
        "plain": {"text": "synthetic"},
        "packet": {"sources": []},
        "valid_ids": ["e1"],
    }

    def reply(**kwargs):
        assert "TEST_SECRET" not in str(kwargs) and "0.123456" not in str(kwargs)
        payload = {
            "probabilities": [0.6, 0.1, 0.3],
            "support_ids": ["e1"],
            "counter_ids": [],
            "sufficiency": "adequate",
        }
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(payload)}}
            ]
        }

    obj = SimpleNamespace(create_chat_completion=reply)
    assert s.answer(obj, row, "m", "framework", {})["status"] == "ok"
    assert s.answer(None, row, "m", "framework", {})["status"] == "ok"
    assert s.answer(obj, row, "m", "direct", {})["status"] == "failed"
    row["valid_ids"] = []
    assert (
        s.answer(None, row, "m", "framework", {})["error_type"] == "NoCitableEvidence"
    )


def test_duplicate_gguf(tmp_path):
    a = tmp_path / "a.gguf"
    a.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Repeated"):
        s.identify([a, a])


def test_dataset_and_tier(tmp_path):
    ds = "TAUKADIAL"
    src = tmp_path / "data_audit/full_manifests" / ds
    src.mkdir(parents=True)
    file = src / "manifest.csv"
    file.write_text("subject_id,dataset_id\n1,PROCESS_2\n")
    with pytest.raises(ValueError, match="identity"):
        s.check_cohort(ds, tmp_path, tmp_path, "synthetic")
    file.write_text("subject_id,dataset_id\nSYNTH-01,TAUKADIAL\n")
    with pytest.raises(ValueError, match="Synthetic"):
        s.check_cohort(ds, tmp_path, tmp_path, "local-research")


def test_changed_plan_refused_before_scoring(tmp_path):
    s.save(tmp_path / "plan.json", {"dataset": "PROCESS_2"})
    s.save(tmp_path / "READY.json", {"plan": "changed"})
    with pytest.raises(ValueError, match="Plan"):
        s.evaluate(tmp_path)
