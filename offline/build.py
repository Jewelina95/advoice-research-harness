"""Export a source-only Mac/Linux kit from a named Git commit."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def build(dest, revision):
    commit = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    code = [
        "config",
        "utils",
        "evidence",
        "states",
        "state_graph",
        "transcripts",
        "transcript_sanitization",
        "capacity/run",
        "capacity/packets",
        "capacity/station",
        "capacity/fusion",
    ]
    files = ["src/advoice/" + name + ".py" for name in code]
    files += [
        "offline/" + name
        for name in [
            "Train.command",
            "FinalTest.command",
            "launch.py",
            "run.py",
            "requirements.txt",
            "README_zh.md",
        ]
    ]
    files += [
        "docs/ENGINEERING_LOG_zh.md",
        "docs/CAPACITY_LOCAL_zh.md",
        "docs/CAPACITY_AUDIT_zh.md",
        "AGENTS.md",
    ]
    files += [
        "skills/ad_evidence_diagnostic/" + name + ".md"
        for name in (
            "MEDICAL_SCOPE",
            "TASK_OBSERVABILITY",
            "CONFOUND_AND_DIFFERENTIAL",
            "STATE_KNOWLEDGE",
        )
    ]
    configs = (
        git("ls-tree", "-r", "--name-only", commit, "configs").decode().splitlines()
    )
    files += [
        name
        for name in configs
        if name.endswith(".yaml")
        and name.split("/")[1]
        in {
            "agents",
            "channels",
            "datasets",
            "evaluation",
            "metrics",
            "models",
            "observability",
            "project.yaml",
            "routes",
            "states",
        }
    ]
    items = {f: git("show", commit + ":" + f) for f in files}
    items.update(
        {
            "src/advoice/__init__.py": b"",
            "src/advoice/capacity/__init__.py": b"",
            "REVISION.txt": (commit + "\n").encode(),
        }
    )
    items["SHA256SUMS"] = (
        "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n"
            for name, data in sorted(items.items())
        )
    ).encode()
    with ZipFile(dest, "x") as archive:
        for name, data in sorted(items.items()):
            info = ZipInfo("ADvoiceLocal/" + name)
            info.create_system = 3
            info.external_attr = (
                0o100755 if name.endswith(".command") else 0o100644
            ) << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(commit, len(items), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    build(args.destination, args.revision)
