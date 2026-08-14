from __future__ import annotations

import json
from pathlib import Path

import pytest

from torch2mindspore.discovery import discover
from torch2mindspore.errors import ConverterError, ErrorCode


def _unit(tmp_path: Path, calibration: dict | None = None) -> Path:
    target = tmp_path / "arrival"
    fold = target / "fold-01"
    fold.mkdir(parents=True)
    checkpoint = fold / "checkpoint_best.pt"
    checkpoint.write_bytes(b"fixture")
    (target / "args.json").write_text("{}", encoding="utf-8")
    (fold / "calibration.json").write_text(json.dumps(calibration or {"type": "none"}), encoding="utf-8")
    return checkpoint


def test_discovers_fold_local_unit_and_warns_for_optional_manifest(tmp_path: Path) -> None:
    checkpoint = _unit(tmp_path)
    bundle = discover(checkpoint)
    assert bundle.args == checkpoint.parent.parent / "args.json"
    assert bundle.calibration == checkpoint.parent / "calibration.json"
    assert bundle.feature_manifest is None
    assert bundle.fold_index == 1
    assert len(bundle.warnings) == 1


def test_rejects_last_checkpoint(tmp_path: Path) -> None:
    checkpoint = _unit(tmp_path).with_name("checkpoint_last.pt")
    checkpoint.write_bytes(b"fixture")
    with pytest.raises(ConverterError) as caught:
        discover(checkpoint)
    assert caught.value.code is ErrorCode.UNSUPPORTED_CHECKPOINT_KIND


def test_rejects_reference_escape(tmp_path: Path) -> None:
    checkpoint = _unit(tmp_path, {"type": "terrain_hybrid_blend", "physics_reference_file": "../outside.npz"})
    with pytest.raises(ConverterError) as caught:
        discover(checkpoint)
    assert caught.value.code is ErrorCode.REFERENCE_PATH_ESCAPE


def test_rejects_standalone_best_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint_best.pt"
    checkpoint.write_bytes(b"fixture")
    with pytest.raises(ConverterError) as caught:
        discover(checkpoint)
    assert caught.value.code is ErrorCode.UNSUPPORTED_CHECKPOINT_KIND
