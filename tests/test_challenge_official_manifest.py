from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from advoice.config import ProjectPaths
from advoice.data import build_adress2020_manifest, build_adresso_manifest


def _wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    signal = np.zeros(1600, dtype=np.float32)
    signal[0] = (int(hashlib.sha256(str(path).encode()).hexdigest()[:8], 16) + 1) / 2**32
    sf.write(path, signal, 16000)


def _dataset(tmp_path: Path, dataset_id: str, **extra: object) -> dict[str, object]:
    return {
        "dataset_id": dataset_id,
        "raw_path": "raw",
        "managed_train_root": "train",
        "folder_labels": {"cn": "HC", "ad": "AD"},
        "labels": ["HC", "AD"],
        "task_type": "cookie_theft_picture_description",
        "language": "en",
        "channel": "picture_description_audio_only",
        "speaker_roles": "distributed_segmentation",
        "test_size": 0.25,
        "split_seed": 7,
        **extra,
    }


def test_adresso_enumerates_audio_without_fabricating_segmentation(tmp_path: Path) -> None:
    base = tmp_path / "raw" / "train"
    for folder in ("cn", "ad"):
        for index in range(4):
            case = f"{folder}{index}"
            audio_folder = base / "audio" / folder
            if case == "cn0":
                audio_folder = audio_folder / "nested"
            _wav(audio_folder / f"{case}.wav")
            if index:
                seg = base / "segmentation" / folder / f"{case}.csv"
                seg.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([{"begin": 0, "end": 100, "speaker": "PAR"}]).to_csv(seg, index=False)

    manifest_path = tmp_path / "manifest.csv"
    build_adresso_manifest(
        ProjectPaths(tmp_path), _dataset(tmp_path, "ADReSSo_2021_diagnosis"),
        manifest_path, tmp_path / "audit.json",
    )

    manifest = pd.read_csv(manifest_path).set_index("case_id")
    assert len(manifest) == 8
    for case in ("cn0", "ad0"):
        assert pd.isna(manifest.loc[case, "segmentation_path"])
        assert manifest.loc[case, "analysis_intervals"] == "[]"
        assert manifest.loc[case, "speaker_role_source"] == "unavailable"
    assert manifest.loc["cn1", "speaker_role_source"] == "distributed_segmentation"
    audit = json.loads((tmp_path / "audit.json").read_text())
    assert audit["train_missing_segmentation_recordings"] == 2
    assert audit["warnings"][0].startswith("2 ADReSSo training audio recordings")


def test_official_adress_test_appends_labeled_audio(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    train = raw / "train"
    for folder in ("cc", "cd"):
        (train / "transcription" / folder).mkdir(parents=True, exist_ok=True)
        for index in range(4):
            case = f"{folder}{index}"
            (train / "transcription" / folder / f"{case}.cha").write_text("*PAR: sample\n")
            _wav(train / "Full_wave_enhanced_audio" / folder / f"{case}.wav")
    test = raw / "official" / "test"
    (test / "test_results.txt").parent.mkdir(parents=True, exist_ok=True)
    (test / "test_results.txt").write_text("ID   ; Prediction\nS001 ;\nS002 ;\n")
    (raw / "verified_labels.txt").write_text("ID   ; Prediction\nS001 ; HC\nS002 ; AD\n")
    for case in ("S001", "S002"):
        _wav(test / "Full_wave_enhanced_audio" / f"{case}.wav")
        (test / "transcription" / f"{case}.cha").parent.mkdir(parents=True, exist_ok=True)
        (test / "transcription" / f"{case}.cha").write_text("*PAR: fixture\n")
    config = _dataset(
        tmp_path, "ADReSS_2020", managed_test_root="official/test", use_official_test=True,
        official_test_label_path="verified_labels.txt",
        official_test_label_provenance="fixture labels with documented source",
        task_type="cookie_theft_picture_description", channel="picture_description",
    )

    manifest_path = tmp_path / "manifest.csv"
    build_adress2020_manifest(ProjectPaths(tmp_path), config, manifest_path, tmp_path / "audit.json")

    manifest = pd.read_csv(manifest_path)
    official = manifest[manifest["split"] == "test"]
    assert set(official["case_id"]) == {"S001", "S002"}
    assert set(official["label"]) == {"HC", "AD"}
    assert official["analysis_intervals"].eq("[]").all()
    assert official["speaker_role_source"].eq("CHAT_PAR_INV").all()
    assert official["transcript_path"].str.endswith(".cha").all()
    assert len(manifest[manifest["split"] == "train"]) == 8
    audit = json.loads((tmp_path / "audit.json").read_text())
    assert audit["official_test_label_path"] == "verified_labels.txt"
    assert audit["official_test_label_provenance"] == "fixture labels with documented source"
    assert audit["official_test_label_sha256"] == hashlib.sha256((raw / "verified_labels.txt").read_bytes()).hexdigest()
    assert "missing_segmentation_recordings" not in audit


def test_adress_training_audio_without_chat_is_not_silently_dropped(tmp_path: Path) -> None:
    _wav(tmp_path / "raw/train/Full_wave_enhanced_audio/cc/orphan.wav")
    with pytest.raises(ValueError, match="lacks its expected CHAT"):
        build_adress2020_manifest(
            ProjectPaths(tmp_path), _dataset(tmp_path, "ADReSS_2020"),
            tmp_path / "manifest.csv", tmp_path / "audit.json",
        )


@pytest.mark.parametrize(
    "contents, expected",
    [
        ("ID,Prediction\nx,HC\n", {"x": "HC"}),
        ("ID,Prediction\nx,\n", None),
        ("ID,Prediction\n,HC\n", None),
        ("ID,Prediction\nx,UNKNOWN\n", None),
    ],
)
def test_adresso_official_test_requires_known_complete_labels(
    tmp_path: Path, contents: str, expected: dict[str, str] | None
) -> None:
    raw = tmp_path / "raw" / "official"
    labels = raw / "verified_labels.csv"
    labels.parent.mkdir(parents=True)
    labels.write_text(contents)
    (raw / "test_results_task1.csv").write_text("ID,Prediction\nx,\n")
    _wav(raw / "audio" / "x.wav")
    config = _dataset(
        tmp_path, "ADReSSo_2021_diagnosis", managed_test_root="official", use_official_test=True,
        official_test_label_path="official/verified_labels.csv",
        official_test_label_provenance="fixture labels with documented source",
    )
    manifest_path = tmp_path / "manifest.csv"

    if expected is None:
        with pytest.raises(ValueError):
            build_adresso_manifest(ProjectPaths(tmp_path), config, manifest_path, tmp_path / "audit.json")
    else:
        # Training fixture supplies enough labeled subjects for the deterministic split.
        for folder in ("cn", "ad"):
            for index in range(4):
                case = f"{folder}{index}"
                _wav(tmp_path / "raw" / "train" / "audio" / folder / f"{case}.wav")
        build_adresso_manifest(ProjectPaths(tmp_path), config, manifest_path, tmp_path / "audit.json")
        manifest = pd.read_csv(manifest_path)
        row = manifest.loc[manifest["case_id"].eq("x")].iloc[0]
        assert row["split"] == "test"
        assert row["label"] == "HC"
        assert row["analysis_intervals"] == "[]"
        assert row["speaker_role_source"] == "unavailable"
        audit = json.loads((tmp_path / "audit.json").read_text())
        assert audit["passed"]
        assert audit["official_test_label_provenance"] == "fixture labels with documented source"


def test_official_audio_without_label_fails(tmp_path: Path) -> None:
    raw = tmp_path / "raw" / "official"
    raw.mkdir(parents=True)
    (raw / "verified_labels.csv").write_text("ID,Prediction\nx,HC\n")
    _wav(raw / "audio" / "x.wav")
    _wav(raw / "audio" / "y.wav")
    with pytest.raises(ValueError, match="ID/audio mismatch"):
        build_adresso_manifest(
            ProjectPaths(tmp_path),
            _dataset(
                tmp_path, "ADReSSo_2021_diagnosis", managed_test_root="official", use_official_test=True,
                official_test_label_path="official/verified_labels.csv",
                official_test_label_provenance="fixture labels with documented source",
            ),
            tmp_path / "manifest.csv", tmp_path / "audit.json",
        )


def test_official_test_requires_explicit_label_provenance(tmp_path: Path) -> None:
    raw = tmp_path / "raw" / "official"
    (raw / "test_results_task1.csv").parent.mkdir(parents=True)
    (raw / "test_results_task1.csv").write_text("ID,Prediction\nx,HC\n")
    _wav(raw / "audio" / "x.wav")
    config = _dataset(
        tmp_path, "ADReSSo_2021_diagnosis", managed_test_root="official", use_official_test=True,
        official_test_label_path="official/test_results_task1.csv",
    )
    with pytest.raises(ValueError, match="official_test_label_path and official_test_label_provenance"):
        build_adresso_manifest(
            ProjectPaths(tmp_path), config, tmp_path / "manifest.csv", tmp_path / "audit.json",
        )


def test_official_adresso_uses_available_segmentation(tmp_path: Path) -> None:
    raw = tmp_path / "raw" / "official"
    (raw / "test_results_task1.csv").parent.mkdir(parents=True)
    (raw / "verified_labels.csv").write_text("ID,Prediction\nx,HC\n")
    (raw / "test_results_task1.csv").write_text("ID,Prediction\nx,\n")
    _wav(raw / "audio" / "x.wav")
    seg = raw / "segmentation" / "x.csv"
    seg.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"begin": 0, "end": 100, "speaker": "PAR"}]).to_csv(seg, index=False)
    for folder in ("cn", "ad"):
        for index in range(4):
            _wav(tmp_path / "raw" / "train" / "audio" / folder / f"{folder}{index}.wav")
    config = _dataset(
        tmp_path, "ADReSSo_2021_diagnosis", managed_test_root="official", use_official_test=True,
        official_test_label_path="official/verified_labels.csv",
        official_test_label_provenance="fixture labels with documented source",
    )

    manifest_path = tmp_path / "manifest.csv"
    build_adresso_manifest(ProjectPaths(tmp_path), config, manifest_path, tmp_path / "audit.json")

    row = pd.read_csv(manifest_path).set_index("case_id").loc["x"]
    assert row["speaker_role_source"] == "distributed_segmentation"
    assert row["segmentation_path"].endswith("/segmentation/x.csv")
    assert row["analysis_intervals"] == "[[0.0, 0.1]]"
