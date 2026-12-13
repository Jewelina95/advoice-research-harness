"""Rescore a locked PREPARE pair without making another Agent call."""
import argparse
from collections import Counter
import json
from pathlib import Path

from advoice.pilot.local_prepare import DATASET, PILOT_TASK, SEED, digest, pseudo, read
from advoice.pilot.runner import _atomic_json, score_locked_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    path = args.run
    assignment = json.loads((path / "assignment.json").read_text())
    locked = json.loads((path / "locked_predictions.json").read_text())
    traces = json.loads((path / "traces.json").read_text())
    holdout = set(assignment["holdout"])
    development = set(assignment["development"])
    if (set(locked["assigned"]) != {DATASET} or set(locked["assigned"][DATASET]) != holdout
            or development & holdout or set(traces) != development | holdout):
        raise ValueError("Assignment, trace, and prediction denominators differ.")
    raw = read(args.manifest, usecols=["subject_id", "split", "task_type", "label"])
    source = raw.loc[raw.split.eq("test") & raw.task_type.eq(PILOT_TASK)]
    selected = sorted(source.subject_id, key=lambda sid: digest([SEED, "holdout", sid]))[:len(holdout)]
    targets = {pseudo("sub", DATASET, sid) for sid in selected}
    if targets != holdout:
        raise ValueError("Current source does not reproduce the frozen holdout assignment.")
    truth = {pseudo("sub", DATASET, r.subject_id): r.label
             for r in source.itertuples() if r.subject_id in selected}
    result = score_locked_predictions(locked["rows"], truth, seed=SEED,
                                      assigned_subjects=locked["assigned"], lock=locked["lock"],
                                      primary_pair_only=True)
    counts = Counter(f'{row["split"]}:{row["v0_status"]}' for row in traces.values())
    usage = [u for row in traces.values() for u in row["usage"]]
    result.update(scope="exploratory_prepare_local_agent_pilot", model=assignment["model"],
        task_scope=assignment["task_scope"], development_n=len(development), holdout_n=len(holdout),
        class_counts=dict(Counter(truth.values())), v0_counts=dict(counts),
        holdout_fallback_n=sum(r["arm"] == "J-AS" and r["status"] == "fallback" for r in locked["rows"]),
        replay_recomputed_n=sum(row["recomputed"] > 0 for row in traces.values()),
        replay_changed_n=sum(row["meaningful_change"] for row in traces.values()),
        usage={"trace_attempt_records": len(usage), "cached_records": sum(u["cache_status"] == "hit" for u in usage),
               "logged_input_tokens": sum(u["input_tokens"] or 0 for u in usage),
               "logged_output_tokens": sum(u["output_tokens"] or 0 for u in usage)},
        external_patient_requests=0, scoring_source_sha256=digest(args.manifest.read_bytes()))
    _atomic_json(path / "paired_metrics.json", result)
    print(json.dumps({k: result[k] for k in ("paired", "v0_counts", "replay_recomputed_n", "holdout_fallback_n")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
