from dataclasses import replace

import pytest

from advoice.pilot import contracts as c
from advoice.pilot.local_mlx import _response
from advoice.pilot.local_prepare import PrepareReplay, digest
from advoice.pilot.runtime import ProviderRequest, ProviderUsage
from test_pilot_interventions import BUNDLE, _runtime_snapshot


def test_local_output_does_not_fabricate_a_score_or_accept_unknown_citation():
    evidence = {"evidence_id": "e1", "state_id": "S01", "source_modality": "audio",
                "provenance": {"source_segment_ids": ["seg_0000000000000501"]}}
    state = {"state_id": "S01", "state_z": 1.5, "observability": {"status": "observed"},
             "supporting_evidence_ids": ["e1"], "counter_evidence_ids": []}
    request = ProviderRequest("r", "r", "cache", "model", {}, "v0", "parent", "ops", "prompt", {},
        {"route": {"class_order": ["HC", "MCI", "AD"]}, "snapshot_hash": "x", "state_cards": [state]})
    usage = ProviderUsage(12, 8, 0)
    assert _response(request, {"scores": [0, 2, 4], "cite": [2], "remeasure": None}, usage, [evidence]).status == "provider_failure"
    result = _response(request, {"scores": [0, 2, 4], "cite": [1], "remeasure": 1}, usage, [evidence])
    assert result.payload["ordinal_scores"] == {"HC": 0, "MCI": 2, "AD": 4}
    assert result.payload["operations"][0]["citations"] == ["e1"]
    result_v1 = _response(replace(request, assessment_round="v1"),
                          {"scores": [0, 2, 4], "cite": [1], "remeasure": 1}, usage, [evidence])
    assert result_v1.payload["operations"] == []


def test_replay_fails_closed_when_the_bound_audio_has_changed(tmp_path):
    original = _runtime_snapshot()
    original_asset = next(iter(original.subject.raw_hashes))
    audio = tmp_path / "recording.wav"
    audio.write_bytes(b"changed")
    subject = replace(original.subject, raw_hashes={original_asset: digest(b"original")})
    snapshot = replace(original, subject=subject, snapshot_hash="")
    executor = PrepareReplay({}, {original_asset: {"audio_path": str(audio)}}, BUNDLE)
    op = c.ReviewOperation(operation_id="op", state_id="timing",
        action="deterministic_remeasurement", citations=("e001",),
        source_segment_ids=("seg_0000000000000501",), reason="check",
        method_hash=executor.operation_registry["deterministic_remeasurement"])
    replay = executor.replay(snapshot, (op,))
    assert not replay.valid
    assert replay.reason == "source_hash_changed"
    assert replay.after == snapshot
