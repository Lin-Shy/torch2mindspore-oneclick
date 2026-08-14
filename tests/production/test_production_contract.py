from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from torch2mindspore.converter import inspect_source


@pytest.mark.production
def test_all_production_best_checkpoints_inspect_and_cover_29_signatures() -> None:
    root_value = os.environ.get("PT2MS_BASELINE_ARTIFACT_ROOT")
    if not root_value:
        pytest.skip("PT2MS_BASELINE_ARTIFACT_ROOT is not configured")
    root = Path(root_value).resolve()
    checkpoints = sorted(root.rglob("checkpoint_best.pt"))
    assert len(checkpoints) == 360
    signatures: set[str] = set()
    for path in checkpoints:
        source = inspect_source(path)
        entries = tuple(
            (name, tuple(value.shape), str(value.dtype)) for name, value in source.checkpoint["state_dict"].items()
        )
        signatures.add(hashlib.sha256(repr(entries).encode()).hexdigest()[:16])
    assert len(signatures) == 29
