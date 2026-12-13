#!/usr/bin/env python3
"""CLI for the bounded evidence-state pilot runner.

This command defaults to no paid execution. ``--dry-run`` creates only
structural stage records and stamps fake-provider records as test-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import yaml

from advoice.pilot.runner import PilotRunner, RunnerError, STAGES, validate_frozen_inputs


def _config(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise RunnerError(f"Cannot load runner config: {path}") from exc
    if not isinstance(value, dict):
        raise RunnerError("Runner config must be a YAML mapping.")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the bounded evidence-state pilot.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--validate-freeze", type=Path, help="Validate a local inventory and split without inference.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--provider", choices=("fake", "configured"), default="configured")
    parser.add_argument("--allow-paid", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["local-prepare"]:
        from advoice.pilot.local_prepare import main as run_local_prepare

        return run_local_prepare(argv[1:])
    args = _parser().parse_args(argv)
    try:
        if args.validate_freeze is not None:
            if args.allow_paid or args.resume or args.dry_run or args.stage != "all":
                raise RunnerError("--validate-freeze is a standalone local check.")
            print(json.dumps(validate_frozen_inputs(args.validate_freeze, args.run_dir), sort_keys=True))
            return 0
        if args.allow_paid and args.dry_run:
            raise RunnerError("--allow-paid and --dry-run cannot be combined.")
        runner = PilotRunner(
            _config(args.config), args.run_dir, provider=args.provider,
            allow_paid=args.allow_paid, dry_run=args.dry_run, resume=args.resume,
        )
        records = runner.run(args.stage)
    except RunnerError as exc:
        print(f"pilot runner: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"run_dir": str(args.run_dir), "code_sha": records[0]["code_sha"],
                      "config_hash": records[0]["config_hash"], "stages": [
        {"stage": record["stage"], "status": record["status"], "output_hash": record["output_hash"]}
        for record in records
    ]}, sort_keys=True))
    expected_status = "dry_run" if args.dry_run else "succeeded"
    return 0 if all(record["status"] == expected_status for record in records) else 2


if __name__ == "__main__":
    raise SystemExit(main())
