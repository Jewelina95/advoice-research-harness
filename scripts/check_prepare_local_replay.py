"""Exercise deterministic remeasurement on real development audio, outside scoring."""
import argparse
from dataclasses import replace
from pathlib import Path

from advoice.pilot import contracts as c, learning as l
from advoice.pilot.local_prepare import BASE, ORDER, STATES, compile_cases
from advoice.pilot.runner import _atomic_json
from advoice.pilot.runtime import _run_replay, build_case_packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases, labels, _, executor, source_hash = compile_cases(
        args.manifest, args.artifacts, args.output, n_per_class=12, n_test=30)
    for sid in sorted(labels):
        snapshot = cases[sid].evidence_snapshot
        for item in snapshot.evidence:
            body = item.body
            segments = body["provenance"]["source_segment_ids"]
            if not body["observable"] or body["source_modality"] != "audio" or not segments:
                continue
            op = c.ReviewOperation(operation_id="explicit_replay_check", state_id=body["state_id"],
                action="deterministic_remeasurement", citations=(body["evidence_id"],),
                source_segment_ids=segments, reason="engineering_replay_check",
                method_hash=executor.operation_registry["deterministic_remeasurement"])
            try:
                op.validate_snapshot(snapshot)
            except c.PilotContractError:
                continue
            if not executor.authorize_operation(op, snapshot).accepted:
                continue
            dev = l.FoldInputs({key: cases[key] for key in labels}, labels)
            base, state = l.FixedPilotBasePredictorAdapter(), l.FixedPilotReplayPredictorAdapter()
            registry = l.create_trusted_adapter_registry((base, state), class_order=ORDER,
                feature_names_by_role={"base": BASE + STATES, "replay": STATES})
            config = l.FrozenFoldConfig(ORDER, BASE + STATES, STATES, "prepare_fixed_base_v1",
                executor.replay_model_id, base_adapter=base, replay_adapter=state,
                development_manifest=l.seal_development_manifest(dev), trusted_adapter_registry=registry)
            validation = tuple(k for k in labels if cases[k].subject.fold_id == snapshot.subject.fold_id)
            artifact = l.fit_fold(dev, tuple(k for k in labels if k not in validation), validation, config)
            snapshot = replace(snapshot, reference_fit_id=artifact.reference_fit_id,
                reference_fit_hash=artifact.reference_fit_hash, snapshot_hash="")
            prediction = l.predict_fold(artifact, replace(cases[sid], evidence_snapshot=snapshot))
            replay = _run_replay(snapshot, (op,), executor, build_case_packet(snapshot, executor))
            after = prediction.replay_context.score_after(dict(replay.after_state_scores)) if replay.valid else None
            output = {"scope": "explicit_real_audio_replay_not_agent_triggered_not_scored",
                      "source_hash": source_hash, "metric_id": body["metric_id"],
                      "valid": replay.valid, "reason": replay.reason,
                      "recomputed_n": len(replay.recomputed_ids), "changed": replay.meaningful_change,
                      "states_changed": sum(d is not None and abs(d) > 1e-12 for d in replay.state_delta.values()),
                      "source_spans": len(segments), "class_order": list(ORDER),
                      "replay_branch_probabilities_before": prediction.state_probabilities,
                      "replay_branch_probabilities_after": after,
                      "base_branch_probabilities_unchanged": prediction.base_probabilities,
                      "fit_excludes_target": sid not in artifact.fit_ids}
            _atomic_json(args.output / "explicit_real_audio_replay.json", output)
            print(output, flush=True)
            return 0 if replay.valid else 2
    raise RuntimeError("No source-bound development evidence for the replay check.")


if __name__ == "__main__":
    raise SystemExit(main())
