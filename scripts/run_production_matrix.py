from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from torch2mindspore.converter import convert_checkpoint, inspect_source
from torch2mindspore.pytorch_reader import safe_load_checkpoint


def structure_signature(checkpoint: dict[str, Any]) -> str:
    entries = tuple((name, tuple(value.shape), str(value.dtype)) for name, value in checkpoint["state_dict"].items())
    return hashlib.sha256(repr(entries).encode()).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.environ.get("PT2MS_BASELINE_ARTIFACT_ROOT"))
    parser.add_argument("--output", default="outputs/production-matrix")
    parser.add_argument("--report", default="production-matrix-report.json")
    parser.add_argument("--inspect-all", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not args.root:
        parser.error("--root or PT2MS_BASELINE_ARTIFACT_ROOT is required")
    root = Path(args.root).expanduser().resolve()
    checkpoints = sorted(root.rglob("checkpoint_best.pt"))
    representatives: dict[str, Path] = {}
    errors: list[dict[str, str]] = []
    if args.inspect_all:
        for path in checkpoints:
            try:
                inspect_source(path)
            except Exception as exc:  # report the complete read-only audit
                errors.append({"phase": "inspect", "checkpoint": path.relative_to(root).as_posix(), "error": str(exc)})
    for path in checkpoints:
        checkpoint = safe_load_checkpoint(path)
        signature = structure_signature(checkpoint)
        representatives.setdefault(signature, path)
    cases: list[dict[str, Any]] = []
    for signature, path in sorted(representatives.items()):
        try:
            artifact, manifest = convert_checkpoint(path, output=args.output)
            cases.append(
                {
                    "signature": signature,
                    "checkpoint": path.relative_to(root).as_posix(),
                    "artifact": artifact.name,
                    "identity": manifest["identity"],
                    "validation": manifest["validation"],
                    "status": "pass",
                }
            )
        except Exception as exc:
            errors.append(
                {
                    "phase": "convert",
                    "signature": signature,
                    "checkpoint": path.relative_to(root).as_posix(),
                    "error": str(exc),
                }
            )
    report = {
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "checkpoint_count": len(checkpoints),
        "signature_count": len(representatives),
        "inspect_all": bool(args.inspect_all),
        "passed": len(cases),
        "failed": len(errors),
        "cases": cases,
        "errors": errors,
    }
    report_path = Path(args.report).expanduser().resolve()
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({key: report[key] for key in ("checkpoint_count", "signature_count", "passed", "failed")}, indent=2)
    )
    return 0 if not errors and len(checkpoints) == 360 and len(representatives) == 29 else 1


if __name__ == "__main__":
    sys.exit(main())
