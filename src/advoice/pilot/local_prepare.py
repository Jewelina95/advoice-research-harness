"""Bounded PREPARE Agent experiment with an offline model and locked predictions."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import pandas as pd

from advoice.config import load_all, project_root
from advoice.evidence import (
    ConfoundSets, EvidencePermissions, EvidenceProvenance, MetricEvidenceV2,
    ReferenceMetadata, ReliabilityComponents, build_metric_evidence,
)
from advoice.features import extract_audio_file
from advoice.states import build_state_cards_frame
from . import contracts as c
from . import learning as l
from .local_mlx import LocalMLXProvider, REMEASURE_HASH
from .runner import DiskAssessmentCache, _atomic_json, prediction_lock, score_locked_predictions
from .runtime import (
    OperationAuthorization, ReplayExecution, RuntimeBudget, SkillBundle, SkillDocument,
    assess_and_replay, canonical_operation_registry_hash, canonical_skill_bundle_hash,
)


DATASET = "PREPARE_DrivenData"
PILOT_TASK = "picture_description"
ORDER = ("HC", "MCI", "AD")
SEED = 20260924
STATES = ("S01", "S02", "S03", "S05", "S06", "S07", "S08", "S10", "S12", "S14")
BASE = ("silence_fraction", "long_pause_rate_min", "pause_mean_sec", "voiced_fraction",
        "speech_run_mean_sec", "f0_iqr_hz", "speech_rate_wpm", "lexical_mattr50",
        "content_word_ratio", "filler_rate_100w", "picture_content_unit_coverage")


def digest(value):
    raw = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def pseudo(kind, *values):
    return f"{kind}_{digest(values)[:24]}"


def number(x):
    return float(x) if pd.notna(x) and math.isfinite(float(x)) else None


def read(path, **kwargs):
    return pd.read_csv(path, dtype={"subject_id": str, "case_id": str}, low_memory=False, **kwargs)


def read_dev_labels(path, ids):
    import csv

    with path.open(newline="") as handle:
        labels = {r["subject_id"]: r["label"] for r in csv.DictReader(handle)
                  if r["split"] == "train" and r["subject_id"] in ids}
    if set(labels) != ids:
        raise ValueError("Incomplete development labels.")
    return labels


def cards_for(frame, states):
    cards, _ = build_state_cards_frame(frame, states)
    result, observations = [], {}
    for row in cards.to_dict("records"):
        state = row["state_id"]
        if state not in STATES:
            continue
        z = number(row["state_z"])
        support = json.loads(row["supporting_evidence_ids"])
        counter = json.loads(row["counter_evidence_ids"])
        # The graph's lists are report-filtered. The Agent may cite permitted model evidence.
        if z is not None and not (support or counter):
            options = frame.loc[frame.state_id.eq(state) & ~frame.missing, "evidence_id"]
            support = options.iloc[:1].tolist()
        if z is not None and not (support or counter):
            raise ValueError(f"Observed state {state} has no linked evidence.")
        result.append(c.StateCardBody.from_state_card({
            "state_id": state, "state_z": z, "available": z is not None,
            "supporting_evidence_ids": [evidence_key(state, key) for key in support],
            "counter_evidence_ids": [evidence_key(state, key) for key in counter],
            "confidence": float(row["confidence"]),
        }))
        observations[state] = c.Observability(status="observed" if z is not None else "missing",
                                               reason=None if z is not None else "no_observable_family_evidence")
    if set(observations) != set(STATES):
        raise ValueError("The PREPARE shared-state signature changed.")
    return tuple(result), observations


def evidence_key(state, metric):
    return f"{state}:{metric}"


class PrepareReplay:
    replay_model_id = "prepare_fixed_state_replay_v1"
    operation_registry = MappingProxyType({
        "deterministic_remeasurement": REMEASURE_HASH,
        **{key: digest(["disabled_in_prepare_pilot", key]) for key in
           ("source_role_span_correction", "unsupported_interpretation_flag", "confound_flag")},
    })
    registry_hash = canonical_operation_registry_hash(operation_registry)

    def __init__(self, cfg, source, bundle):
        self.cfg, self.source, self.bundle = cfg, source, bundle
        self.state_schema_hash = digest(cfg)
        self.frames = {}

    def skill_bundle(self, _):
        return self.bundle

    def transcript_spans(self, _):
        # No raw transcript enters this pilot packet, even though transport is local.
        return ()

    def authorize_operation(self, op, snapshot):
        if op.action != "deterministic_remeasurement":
            return OperationAuthorization(False, "unsupported_in_prepare_pilot")
        evidence = {e.body["evidence_id"]: e.body for e in snapshot.evidence}
        if not set(op.citations) <= evidence.keys():
            return OperationAuthorization(False, "missing_measurement")
        for key in op.citations:
            item = evidence[key]
            if (item["source_modality"] != "audio" or item["provenance"]["source_asset_id"] not in self.source
                    or not set(op.source_segment_ids) <= set(item["provenance"]["source_segment_ids"])):
                return OperationAuthorization(False, "not_bound_audio_measurement")
            if sum(other["metric_instance_id"] == item["metric_instance_id"] for other in evidence.values()) != 1:
                return OperationAuthorization(False, "shared_measurement_requires_multi_state_review")
        return OperationAuthorization(True, None)

    def replay(self, snapshot, operations):
        def invalid(reason):
            return ReplayExecution(snapshot, (), (), "local_remeasure", False, reason)

        updates = {}
        for op in operations:
            for key in op.citations:
                item = next(e.body for e in snapshot.evidence if e.body["evidence_id"] == key)
                asset = item["provenance"]["source_asset_id"]
                row = self.source[asset]
                if digest(Path(row["audio_path"]).read_bytes()) != snapshot.subject.raw_hashes[asset]:
                    return invalid("source_hash_changed")
                if asset not in updates:
                    updates[asset], _ = extract_audio_file(row)
        frame = self.frames[snapshot.subject.subject_id].copy()
        evidence = list(snapshot.evidence)
        changed, recomputed = [], []
        for op in operations:
            for key in op.citations:
                i = next(i for i, e in enumerate(evidence) if e.body["evidence_id"] == key)
                item = MetricEvidenceV2.from_mapping(evidence[i].body)
                value = number(updates[item.provenance.source_asset_id][item.metric_id])
                if value is None:
                    return invalid("remeasurement_unavailable")
                recomputed.append(key)
                if math.isclose(value, item.value, rel_tol=1e-7, abs_tol=1e-8):
                    continue
                changed.append(key)
                evidence[i] = c.MetricEvidenceBody.from_evidence(replace(item, value=value))
                z = (value - item.reference.median) / item.reference.scale
                where = frame.evidence_id.eq(item.metric_instance_id)
                frame.loc[where, ["value", "robust_z", "directional_z"]] = [value, z, z * item.direction]
        if not changed:
            return ReplayExecution(snapshot, (), tuple(recomputed), "local_remeasure", True, None)
        cards, obs = cards_for(frame, self.cfg)
        allowed = {op.state_id for op in operations}
        before = {card.state_id: card for card in snapshot.state_cards}
        if any(card.state_id not in allowed and card != before[card.state_id] for card in cards):
            return invalid("replay_requires_unauthorized_shared_state_update")
        after = replace(snapshot, evidence=tuple(evidence), state_cards=cards, observability=obs, snapshot_hash="")
        return ReplayExecution(after, (), tuple(recomputed), "local_remeasure", True, None)


def bundle_for():
    root = project_root() / "skills/ad_evidence_diagnostic"
    names = ("MEDICAL_SCOPE", "TASK_OBSERVABILITY", "CONFOUND_AND_DIFFERENTIAL", "STATE_KNOWLEDGE")
    return SkillBundle("ad_evidence_diagnostic", "local_prepare_v1", tuple(
        SkillDocument.from_content(document_id=name.lower(), content=(root / f"{name}.md").read_text())
        for name in names
    ), analytical=True)


def compile_cases(manifest_path, artifacts, output, *, n_per_class, n_test):
    cols = ["subject_id", "case_id", "split", "audio_sha256", "task_type", "language", "audio_path", "duration_sec"]
    manifest = read(manifest_path, usecols=cols).set_index("subject_id")
    analysis = read(artifacts / "analysis_manifest.csv", usecols=cols).set_index("subject_id")
    if (not manifest.index.is_unique or not analysis.index.is_unique
            or not manifest[["case_id", "audio_sha256"]].sort_index().equals(
                analysis[["case_id", "audio_sha256"]].sort_index())):
        raise ValueError("PREPARE requires exact one-to-one cached source provenance.")
    if manifest.audio_sha256.duplicated().any():
        raise ValueError("Duplicate audio is not permitted in the PREPARE pilot.")
    features = read(artifacts / "subject_features.csv", usecols=lambda k: k != "label").set_index("subject_id")
    if not features.index.is_unique or set(features.index) != set(manifest.index):
        raise ValueError("PREPARE feature coverage differs from the source.")
    eligible_task = manifest.task_type.eq(PILOT_TASK)
    train = set(manifest.index[manifest.split.eq("train") & eligible_task])
    dev_labels = read_dev_labels(manifest_path, train)

    def ordered(ids, salt):
        return sorted(ids, key=lambda sid: digest([SEED, salt, sid]))

    # Independent reference-only subset: never a prediction target or a fitted classifier row.
    reference = set(ordered((sid for sid in train if dev_labels[sid] == "HC"), "reference")[:180])
    development = {}
    for label in ORDER:
        members = ordered((sid for sid in train - reference if dev_labels[sid] == label), "development")
        if len(members) < n_per_class:
            raise ValueError("Not enough development cases for the frozen class allocation.")
        development.update({sid: f"fold_{i % 3}" for i, sid in enumerate(members[:n_per_class])})
    holdout = tuple(ordered(manifest.index[manifest.split.eq("test") & eligible_task], "holdout")[:n_test])
    if len(holdout) != n_test:
        raise ValueError("Insufficient historical holdout coverage.")
    targets = set(development) | set(holdout)
    cfg = load_all(DATASET)
    bundle = bundle_for()
    if len(reference) != 180:
        raise ValueError("Reference subset is incomplete.")
    data = features.loc[sorted(reference | targets)].copy().reset_index()
    # One recording per PREPARE subject; use its actual task as the reference scope.
    data = data.drop(columns=[key for key in data if key.startswith("task_")])
    data["route_task"] = data.subject_id.map(manifest.task_type)
    if not data.route_task.str.fullmatch("[a-z0-9_]+").all():
        raise ValueError("Unexpected PREPARE task route.")
    data["split"] = data.subject_id.map(lambda sid: "train" if sid in reference else "test")
    data["label"] = data.subject_id.map(lambda sid: "HC" if sid in reference else "unknown")
    with TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp)
        parts, reference_hashes = [], {}
        for task, sub in data.groupby("route_task"):
            if not sub.subject_id.isin(targets).any():
                continue
            if not sub.split.eq("train").any():
                # Unobservable task reference: no fallback to a different task.
                raise ValueError(f"No separate reference cases for task {task}.")
            sub.to_csv(path / "subjects.csv", index=False)
            build_metric_evidence(path / "subjects.csv", cfg["metrics"], path / "evidence.csv", path / "reference.json")
            parts.append(read(path / "evidence.csv"))
            reference_hashes[task] = digest((path / "reference.json").read_bytes())
        raw_evidence = pd.concat(parts, ignore_index=True)
    source_hash = digest({
        "manifest": digest(manifest_path.read_bytes()),
        "features": digest((artifacts / "subject_features.csv").read_bytes()),
        "analysis": digest((artifacts / "analysis_manifest.csv").read_bytes()),
        "references": reference_hashes, "reference_members": digest(sorted(reference)),
    })
    segments = read(artifacts / "segments.csv", usecols=["case_id", "segment_id", "source_spans"])
    by_record = {case: frame for case, frame in segments.groupby("case_id")}
    evidence_by_subject = {sid: frame for sid, frame in raw_evidence.groupby("subject_id")}
    cases, raw_by_asset, labels, held_to_source, frames = {}, {}, {}, {}, {}
    for sid in sorted(targets):
        row = manifest.loc[sid]
        subject_id, case_id = pseudo("sub", DATASET, sid), pseudo("case", DATASET, sid)
        asset = pseudo("asset", row.audio_sha256)
        task = row.task_type
        subject = c.SubjectRow(dataset_id=DATASET, subject_id=subject_id, source_group_id=pseudo("grp", DATASET, sid),
                               partition="development" if sid in development else "holdout", task="hc_mci_ad",
                               class_order=ORDER, language=row.language, channel="structured_task_audio",
                               task_ids=(task,), role="unknown", fold_id=development.get(sid, "holdout"),
                               raw_hashes={asset: row.audio_sha256}, source_version="prepare_local_pilot_v1")
        frame = evidence_by_subject[sid].copy()
        frame = frame.loc[frame.state_id.isin(STATES)].copy()
        frame["subject_id"], frame["case_id"], frame["task_id"] = subject_id, case_id, task
        frame["evidence_id"] = frame.metric_instance_id
        source_segments = []
        for seg in by_record.get(row.case_id, pd.DataFrame()).itertuples():
            for i, (start, end) in enumerate(json.loads(seg.source_spans)):
                if end > start:
                    source_segments.append(c.SourceSegment(segment_id=pseudo("seg", asset, seg.segment_id, i),
                        source_asset_id=asset, start_seconds=start, end_seconds=end, role="unknown"))
        linked_segments = tuple(s.segment_id for s in source_segments)
        evidence = []
        member_states = {}
        for definition in cfg["states"]["states"]:
            for metric in definition["metrics"]:
                member_states.setdefault(metric, set()).add(definition["id"])
        for item in frame.itertuples():
            observable = not item.missing and number(item.value) is not None
            for state_id in sorted(member_states.get(item.metric_id, {item.state_id})):
                evidence.append(c.MetricEvidenceBody.from_evidence(MetricEvidenceV2(
                evidence_id=evidence_key(state_id, item.evidence_id), metric_id=item.metric_id,
                metric_instance_id=item.metric_instance_id,
                subject_id=subject_id, case_id=case_id, state_id=state_id, task_id=task,
                value=number(item.value), source_modality=item.source_modality, direction=item.direction,
                observable=observable, unavailable_reason=None if observable else "unavailable_reference_or_value",
                reference=ReferenceMetadata(median=item.reference_median, scale=item.reference_scale,
                    sample_size=item.reference_sample_size, artifact_id="independent_task_reference",
                    artifact_hash=reference_hashes[task], scope=item.reference_scope),
                reliability_components=ReliabilityComponents(measurement_stability=item.reliability),
                confounds=ConfoundSets(potential=tuple(json.loads(item.confound_tags))),
                provenance=EvidenceProvenance(source_asset_id=asset,
                    source_segment_ids=linked_segments if item.source_modality == "audio" else (),
                    method_version="cached_local_measurement_v1", generated_by="advoice_local"),
                permissions=EvidencePermissions(inference=True, report=bool(item.report_permission)),
                consumed_by_supervised=True,
            )))
        cards, observations = cards_for(frame, cfg["states"])
        snapshot = c.EvidenceSnapshot(subject=subject, case_id=case_id, state_version="prepare_local_v1",
            reference_fit_id="independent_task_reference", reference_fit_hash=reference_hashes[task],
            evidence=tuple(evidence), state_cards=cards, source_segments=tuple(source_segments),
            observability=observations, confounds={"potential": (), "observed": (), "ruled_out": ()},
            skill_hash=canonical_skill_bundle_hash(bundle), extractor_hash=digest(Path(__file__).read_bytes()))
        snapshot.to_inference_dict()
        state = {card.state_id: card.state_z for card in cards}
        base = {**{key: number(features.loc[sid].get(key)) for key in BASE}, **state}
        provenance = l.PreparedFeatureProvenance.from_features(subject=subject, base_features=base,
            state_features=state, origin="real_prepared", source_manifest_hash=source_hash)
        cases[subject_id] = l.FoldCaseInput(subject, base, state, snapshot, provenance)
        frames[subject_id] = frame
        if sid in development:
            labels[subject_id] = dev_labels[sid]
        else:
            held_to_source[subject_id] = sid
        # Acoustic replay uses the original audio only; never loads text or truth.
        raw_by_asset[asset] = {**row.to_dict(), "case_id": case_id, "subject_id": subject_id,
                              "dataset_id": DATASET, "split": "test", "label": "unknown",
                              "analysis_intervals": "[]", "transcript_path": "", "role_filter_required": False}
    replay = PrepareReplay(cfg["states"], raw_by_asset, bundle)
    replay.frames = frames
    return cases, labels, held_to_source, replay, source_hash


def run(manifest, artifacts, output, provider, *, n_per_class=12, n_test=30):
    output.mkdir(parents=True, exist_ok=True)
    cases, labels, holdout, executor, source_hash = compile_cases(
        manifest, artifacts, output, n_per_class=n_per_class, n_test=n_test)
    development = l.FoldInputs({sid: cases[sid] for sid in labels}, labels)
    base, state = l.FixedPilotBasePredictorAdapter(), l.FixedPilotReplayPredictorAdapter()
    registry = l.create_trusted_adapter_registry((base, state), class_order=ORDER,
        feature_names_by_role={"base": BASE + STATES, "replay": STATES})
    config = l.FrozenFoldConfig(ORDER, BASE + STATES, STATES, "prepare_fixed_base_v1",
        executor.replay_model_id, base_adapter=base, replay_adapter=state,
        development_manifest=l.seal_development_manifest(development), trusted_adapter_registry=registry)
    _atomic_json(output / "assignment.json", {"dataset": DATASET, "development": sorted(labels),
        "holdout": sorted(holdout), "model": provider.model_id, "source_hash": source_hash,
        "selection": "fixed_development_class_allocation_and_label_blind_holdout_hash",
        "reference_only_subjects": 180, "task_scope": PILOT_TASK})

    def predict(artifact, case):
        snap = replace(case.evidence_snapshot, reference_fit_id=artifact.reference_fit_id,
                       reference_fit_hash=artifact.reference_fit_hash, snapshot_hash="")
        return l.predict_fold(artifact, replace(case, evidence_snapshot=snap))

    folds, predictions = [], []
    for i in range(3):
        val = tuple(sid for sid in labels if cases[sid].subject.fold_id == f"fold_{i}")
        fit = tuple(sid for sid in labels if sid not in val)
        artifact = l.fit_fold(development, fit, val, config)
        folds.append(artifact)
        predictions.extend(predict(artifact, cases[sid]) for sid in val)
    seal = l.seal_fold_artifacts(folds, predictions)
    cache = DiskAssessmentCache(output / "cache")
    cap = 2 * len(cases)
    budget = RuntimeBudget(cap, cap, cap * 18000, cap * 200, cap, cap * 18201, 0.01,
                           timeout_seconds=90, transport_retry_max=0, max_concurrency=1,
                           max_input_tokens_per_attempt=18000, max_output_tokens_per_attempt=200,
                           max_reasoning_tokens_per_attempt=1, max_usd_per_attempt=0.00001)
    traces, counters = {}, Counter()

    def assess(prediction, split):
        result = assess_and_replay(prediction.evidence_snapshot, provider, executor, budget, cache)
        row = l.bind_runtime_assessment(prediction, result, {k: k for k in STATES})
        sid = prediction.subject.subject_id
        counters[(split, result.assessment_v0.status)] += 1
        replay = result.replay
        traces[sid] = {"split": split, "v0_status": result.assessment_v0.status,
                       "v0_reason": result.assessment_v0.failure_reason,
                       "joint_fallback_reason": result.j_as_fallback_reason,
                       "v1_status": result.assessment_v1.status if result.assessment_v1 else None,
                       "accepted_ops": len(replay.accepted_ops) if replay else 0,
                       "recomputed": len(replay.recomputed_ids) if replay else 0,
                       "meaningful_change": replay.meaningful_change if replay else False,
                       "state_delta": dict(replay.state_delta) if replay else {},
                       "replay_probability_before": row.state_probabilities_before,
                       "replay_probability_after": row.state_probabilities_after,
                       "state_and_evidence_trace": asdict(result.source_trace),
                       "usage": [usage.to_dict() for usage in result.usage]}
        if len(traces) % 5 == 0 or len(traces) == 1:
            _atomic_json(output / "traces.json", traces)
            print(f"{split}: {len(traces)}/{len(cases)} cases; {result.assessment_v0.status}", flush=True)
        return row

    oof = [assess(prediction, "development") for prediction in predictions]
    calibrators = l.fit_joint_calibrators(oof, labels, l.CalibrationConfig(), seal)
    _atomic_json(output / "calibrators.json", calibrators.to_dict())
    if not all(head.estimable for head in calibrators.arms["J-AS"].values()):
        raise ValueError("Agent calibration lacks valid development cases for all heads.")
    final = l.refit_full_development(development, predictions, seal, config, calibrators=calibrators)
    rows = []
    for sid in holdout:
        row = assess(predict(final, cases[sid]), "holdout")
        for item in l.predict_primary_agent_pair(row, calibrators):
            rows.append({"dataset_id": DATASET, "subject_id": sid, "arm": item.arm, "class_order": ORDER,
                         "status": item.status, "probabilities": item.probabilities, "predicted": item.predicted})
    _atomic_json(output / "traces.json", traces)
    assigned = {DATASET: tuple(holdout)}
    lock = prediction_lock(rows, assigned)
    _atomic_json(output / "locked_predictions.json", {"rows": rows, "assigned": assigned, "lock": lock})
    locked = json.loads((output / "locked_predictions.json").read_text())
    raw = read(manifest, usecols=["subject_id", "split", "label"]).set_index("subject_id")
    truth = {sid: raw.loc[source_id, "label"] for sid, source_id in holdout.items()}
    result = score_locked_predictions(locked["rows"], truth, seed=SEED, assigned_subjects=locked["assigned"],
                                      lock=locked["lock"], primary_pair_only=True)
    telemetry = budget.snapshot()
    result.update({"scope": "exploratory_prepare_local_agent_pilot", "model": provider.model_id,
        "development_n": len(labels), "holdout_n": len(holdout), "class_counts": dict(Counter(truth.values())),
        "task_scope": PILOT_TASK,
        "v0_counts": {f"{a}:{b}": n for (a, b), n in counters.items()},
        "holdout_fallback_n": sum(r["arm"] == "J-AS" and r["status"] == "fallback" for r in rows),
        "replay_recomputed_n": sum(x["recomputed"] > 0 for x in traces.values()),
        "replay_changed_n": sum(x["meaningful_change"] for x in traces.values()),
        "budget": {f.name: getattr(telemetry, f.name) for f in fields(telemetry)},
        "external_patient_requests": 0})
    _atomic_json(output / "paired_metrics.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-snapshot", type=Path, required=True)
    p.add_argument("--development-per-class", type=int, default=12, choices=(9, 12, 15, 18))
    p.add_argument("--holdout", type=int, default=30, choices=(18, 24, 30, 36))
    args = p.parse_args(argv)
    os.umask(0o077)
    with LocalMLXProvider(args.model_snapshot) as provider:
        run(args.manifest, args.artifacts, args.output, provider,
            n_per_class=args.development_per_class, n_test=args.holdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
