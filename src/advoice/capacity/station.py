"""One explicitly selected local cohort per run. Use offline/launch.py."""

import argparse
import csv
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

from . import run as r
from .packets import REPO, SEED, digest, save, sha

DATASETS = (
    "PREPARE_DrivenData",
    "PROCESS_2",
    "TAUKADIAL",
    "NCMMSC2021_AD",
    "ADReSS_2020",
    "ADReSSo_2021_diagnosis",
    "DementiaBank_Pitt",
)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def environment(dataset):
    files = (
        "capacity/run.py",
        "capacity/station.py",
        "capacity/packets.py",
        "capacity/fusion.py",
        "transcript_sanitization.py",
        "transcripts.py",
        "states.py",
        "state_graph.py",
        "evidence.py",
        "config.py",
        "utils.py",
    )
    cfg = r.load_all(dataset)
    return {
        "python": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "PyYAML", "jieba")
        },
        "code": {f: sha(REPO / "src/advoice" / f) for f in files},
        "configuration": digest([cfg["dataset"], cfg["states"], cfg["metrics"]]),
    }


def identify(models):
    result = {}
    for i, path in enumerate(models):
        if path.suffix.lower() != ".gguf" or not path.is_file():
            raise ValueError("Expected a local GGUF file")
        checksum = fingerprint(path)
        if checksum in result.values():
            raise ValueError("Repeated local weights")
        result[f"local-{i + 1}-{checksum[:16]}"] = checksum
    return result


def answer(llm, row, model, arm, skills):
    path, key = r.event_path(row, model, arm, skills)
    if path.exists():
        return r.cached(row, model, arm, skills)
    event = {
        "case_id": row["case_id"],
        "dataset": row["dataset"],
        "split": row["split"],
        "arm": arm,
        "requested_model": model,
        "request_hash": key,
        "status": "failed",
    }
    if arm == "framework" and not row["valid_ids"]:
        event.update(error_type="NoCitableEvidence")
    else:
        instruction, data = r.request_text(row, arm, skills)
        schema = r.schema_for(row, arm)
        # One independent chat per case. Never pass the development label or supervised prior.
        reply = llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": instruction
                    + " Return only JSON matching "
                    + json.dumps(schema, separators=(",", ":")),
                },
                {"role": "user", "content": data},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=600,
        )
        choice = reply["choices"][0]
        if choice["finish_reason"] not in ("stop", "length"):
            raise RuntimeError("Unexpected local inference termination")
        raw = choice["message"]["content"]
        event.update(
            returned_model=model,
            raw_output=raw,
            response_status="completed"
            if choice["finish_reason"] == "stop"
            else "incomplete",
        )
        try:
            if event["response_status"] != "completed":
                raise ValueError("Truncated generation")
            obj = json.loads(raw)
            r.validate(
                obj,
                arm,
                row["valid_ids"] if arm == "framework" else [],
                row["order"],
                row["classes"],
            )
        except (ValueError, TypeError) as exc:
            event["error_type"] = type(exc).__name__
        else:
            event.update(output=obj, status="ok")
    save(path, event)
    return r.cached(row, model, arm, skills)


def generate(ds, plan, models):
    from llama_cpp import Llama

    _, cases, skills = r.load_frozen(ds)
    for name, file in zip(plan["models"], models, strict=True):
        llm = Llama(
            model_path=str(file), n_ctx=plan["context"], seed=SEED, verbose=False
        )
        try:
            for i, row in enumerate(cases, 1):
                answer(llm, row, name, "framework", skills)
                if row["split"] == "test":
                    answer(llm, row, name, "direct", skills)
                if i % 10 == 0:
                    print(name, i, len(cases), flush=True)
        finally:
            llm.close()
    if identify(models) != plan["weights"]:
        raise ValueError("Weights changed during execution")


def inputs(ds, root, art, agent):
    files = [
        root / "data_audit/full_manifests" / ds / "manifest.csv",
        art / ds / "analysis_manifest.csv",
        art / ds / "subject_features.csv",
    ]
    if agent:
        files.append(art / ds / "recording_transcripts.csv")
    return {f.name: fingerprint(f) for f in files}


def check_cohort(ds, root, art, tier):
    for path in (
        root / "data_audit/full_manifests" / ds / "manifest.csv",
        art / ds / "subject_features.csv",
        art / ds / "analysis_manifest.csv",
    ):
        with path.open(newline="", encoding="utf-8-sig") as file:
            rows = csv.DictReader(file)
            if "subject_id" not in (rows.fieldnames or []):
                raise ValueError("Missing subject_id")
            for row in rows:
                if "dataset_id" in row and row["dataset_id"] != ds:
                    raise ValueError("Dataset identity mismatch")
                if row["subject_id"].startswith("SYNTH-") and tier != "synthetic":
                    raise ValueError("Synthetic fixture requires --tier synthetic")


def train(args):
    ds = args.dataset
    root = args.root.resolve()
    art = (args.artifacts or root / "artifacts").resolve()
    out = args.output.resolve()
    check_cohort(ds, root, art, args.tier)
    branches = dict(zip(("mhubert", "whisper"), args.audio or []))
    if args.text_embedding:
        branches["text"] = args.text_embedding
    branch_paths = {k: str(v.resolve()) for k, v in branches.items()}
    if out.is_relative_to(REPO) or any(
        (p / ".git").exists() for p in (out, *out.parents)
    ):
        raise ValueError("Use an output directory outside any repository")
    weights = identify(args.gguf)
    r.ROOT, r.legacy.ART, r.OUT = root, art, out
    r.MODELS = tuple(weights) or ("supervised",)
    plan = {
        "protocol": "ADvoice-local-v1",
        "dataset": ds,
        "tier": args.tier,
        "models": list(r.MODELS),
        "weights": weights,
        "branches": branch_paths,
        "embedding_hashes": {k: fingerprint(v) for k, v in branches.items()},
        "context": args.context,
        "environment": environment(ds),
        "root": str(root),
        "artifacts": str(art),
        "inputs": inputs(ds, root, art, bool(weights)),
        "engine": version("llama-cpp-python") if weights else "supervised",
        "seed": SEED,
        "primary": "J-S0" if weights else "S-T",
        "scaling": "F adjacent in supplied order"
        if len(weights) > 1
        else "unavailable",
    }
    if args.resume:
        if (
            not weights
            or read(out / "plan.json") != plan
            or (out / "READY.json").exists()
        ):
            raise ValueError("Resume requires identical unfinished local model plan")
        r.load_frozen(ds)
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(out / "plan.json", plan)
        r.prepare(
            ds,
            branches,
            full_oof=True,
            supervised=not weights,
            serial=True,
            tier=args.tier,
        )
    if read(out / ds / "freeze.json")["embedding_hashes"] != plan["embedding_hashes"]:
        raise ValueError("Embedding mismatch")
    if weights:
        generate(ds, plan, args.gguf)
    r.score(ds, lock_only=True)
    if inputs(ds, root, art, bool(weights)) != plan["inputs"]:
        raise ValueError("Changed inputs")
    lock = out / ds / "private/locked_predictions.json"
    save(out / "READY.json", {"plan": digest(plan), "predictions": sha(lock)})
    print("LOCKED", ds, "Run FinalTest on this directory.", flush=True)


def evaluate(out):
    ready = read(out / "READY.json")
    plan = read(out / "plan.json")
    ds = plan["dataset"]
    if (
        ds not in DATASETS
        or ready["plan"] != digest(plan)
        or plan["environment"] != environment(ds)
    ):
        raise ValueError("Plan, software or configuration mismatch")
    if (out / "SUMMARY.json").exists():
        raise FileExistsError("Already scored. Read SUMMARY.json")
    r.OUT, r.MODELS = out, tuple(plan["models"])
    if ready["predictions"] != sha(out / ds / "private/locked_predictions.json"):
        raise ValueError("Locked predictions changed")
    if (
        inputs(ds, Path(plan["root"]), Path(plan["artifacts"]), bool(plan["weights"]))
        != plan["inputs"]
    ):
        raise ValueError("Input file changed")
    if {k: fingerprint(Path(path)) for k, path in plan["branches"].items()} != plan[
        "embedding_hashes"
    ]:
        raise ValueError("Embedding changed")
    freeze = read(out / ds / "freeze.json")
    if (
        freeze.get("data_tier") != plan["tier"]
        or freeze["embedding_hashes"] != plan["embedding_hashes"]
    ):
        raise ValueError("Frozen experiment does not match local plan")
    r.evaluate_locked(ds)
    results = read(out / ds / "results.json")
    comparisons = [
        x
        for x in results["paired"]
        if x["arm"] + "-" + x["reference"] == plan["primary"]
    ]
    trend = [
        x
        for x in results["paired"]
        if x["arm"] == "F" and x["reference"] in plan["models"]
    ]
    summary = {
        k: plan[k]
        for k in ("tier", "dataset", "protocol", "primary", "models", "scaling")
    }
    summary.update(
        metrics=results["metrics"],
        primary_effects=comparisons,
        adjacent_F=trend,
        all_adjacent_F_positive_point_estimates=all(
            x["macro_f1_delta"] > 0 for x in trend
        )
        if trend
        else None,
    )
    save(out / "SUMMARY.json", summary)
    print("SCORED", ds, plan["tier"], flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="step", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("root", type=Path)
    fit.add_argument("--dataset", choices=DATASETS, required=True)
    fit.add_argument("--tier", choices=("synthetic", "local-research"), required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--artifacts", type=Path)
    fit.add_argument("--gguf", type=Path, nargs="+", default=[])
    fit.add_argument("--context", type=int, default=32768)
    fit.add_argument("--audio", type=Path, nargs=2, metavar=("MHUBERT", "WHISPER"))
    fit.add_argument("--text-embedding", type=Path)
    fit.add_argument("--resume", action="store_true")
    test = sub.add_parser("test")
    test.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.step == "train":
        train(args)
    else:
        evaluate(args.output.resolve())
