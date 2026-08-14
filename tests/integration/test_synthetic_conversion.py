from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from torch2mindspore.canonical_spec import CalibrationSpec, IdentitySpec, InputSpec, ModelSpec, NetworkSpec, OutputSpec
from torch2mindspore.converter import convert_checkpoint
from torch2mindspore.mapping import map_parameters
from torch2mindspore.mindspore_models import build_mindspore_model
from torch2mindspore.runtime import ArtifactLoader, Predictor
from torch2mindspore.source_models import build_source_model
from torch2mindspore.validator import save_and_strict_reload, verify_networks


def _spec(family: str, layout: str) -> ModelSpec:
    return ModelSpec(
        identity=IdentitySpec(
            scene="rigid_ground" if layout == "rigid_ground_legacy" else "city1",
            target="arrival",
            model_family=family,
            suite_name=f"fixture-arrival-{family}-cv",
            fold_index=1,
            dataset_fingerprint="fixture",
        ),
        layout_variant=layout,
        input=InputSpec(
            feature_count=8,
            feature_columns=tuple(f"x{i}" for i in range(8)),
            feature_mean=(0.0,) * 8,
            feature_std=(1.0,) * 8,
            feature_mode="fixture",
            calibration_feature_mode="fixture",
        ),
        network=NetworkSpec(
            activation="silu",
            dropout=0.1,
            norm="batch_norm",
            batch_norm=True,
            hidden_dims=(16, 8) if family == "dnn" else (),
            cnn_channels=(4, 8) if family == "cnn" else (),
            cnn_kernel_size=3 if family == "cnn" else None,
            rnn_hidden_dim=16 if family == "rnn" else None,
            rnn_layers=1 if family == "rnn" else None,
            rnn_cell="gru" if family == "rnn" else None,
            rnn_bidirectional=False if family == "rnn" else None,
            transformer_d_model=8 if family == "transformer" else None,
            transformer_heads=2 if family == "transformer" else None,
            transformer_layers=1 if family == "transformer" else None,
            transformer_ff_dim=16 if family == "transformer" else None,
        ),
        output=OutputSpec(
            target_scale=1.0,
            target_mode="direct",
            transformed_min=-100.0,
            transformed_max=100.0,
            raw_min=-100.0,
            raw_max=100.0,
        ),
        calibration=CalibrationSpec(type="none"),
    )


@pytest.mark.integration
@pytest.mark.parametrize("family", ["dnn", "cnn", "rnn", "transformer"])
@pytest.mark.parametrize("layout", ["standard", "rigid_ground_legacy"])
def test_mapping_parity_and_strict_reload(family: str, layout: str, tmp_path: Path) -> None:
    torch.manual_seed(20260814)
    spec = _spec(family, layout)
    source = build_source_model(spec).eval()
    target = build_mindspore_model(spec)
    report = map_parameters(source.state_dict(), spec, target)
    assert report["unmapped_source"] == []
    assert report["uninitialized_target"] == []
    verification = verify_networks(source, target, spec)
    assert verification.report["network_parity"] == "pass"
    save_and_strict_reload(target, spec, tmp_path / "model.ckpt")


@pytest.mark.integration
def test_full_atomic_artifact_and_runtime(tmp_path: Path) -> None:
    spec = _spec("dnn", "standard")
    source_model = build_source_model(spec).eval()
    target_dir = tmp_path / "arrival"
    fold_dir = target_dir / "fold-01"
    fold_dir.mkdir(parents=True)
    checkpoint = fold_dir / "checkpoint_best.pt"
    torch.save(
        {
            "model": "dnn",
            "state_dict": source_model.state_dict(),
            "epoch": 1,
            "fold_index": 1,
            "feature_mean": [[0.0] * 8],
            "feature_std": [[1.0] * 8],
            "feature_columns": [f"x{i}" for i in range(8)],
            "target_scale": 1.0,
            "target_mode": "direct",
            "target_min": 0.0,
            "target_pred_min": -100.0,
            "target_pred_max": 100.0,
            "target_prediction_bounds": {"min": -100.0, "max": 100.0, "space": "transformed_target"},
            "target_value_min": -100.0,
            "target_value_max": 100.0,
            "target_value_bounds": {"min": -100.0, "max": 100.0, "space": "raw_target"},
            "scene_id": "city1",
            "dataset_fingerprint": "fixture",
        },
        checkpoint,
    )
    args = {
        "scene": "city1",
        "city": "city1",
        "target_key": "arrival",
        "model_family": "dnn",
        "suite_name": "fixture-arrival-dnn-cv",
        "dataset_fingerprint": "fixture",
        "activation": "silu",
        "dropout": 0.1,
        "norm": "batch_norm",
        "batch_norm": True,
        "hidden_dims": "16,8",
        "feature_mode": "fixture",
        "calibration_feature_mode": "fixture",
        "target_mode": "direct",
        "target_log_scale": 1.0,
        "target_min_value": 0.0,
    }
    (target_dir / "args.json").write_text(json.dumps(args), encoding="utf-8")
    (fold_dir / "calibration.json").write_text('{"type":"none"}', encoding="utf-8")
    artifact_path, manifest = convert_checkpoint(checkpoint, output=tmp_path / "outputs")
    assert manifest["deployable"] is True
    assert "2605-large-urban" not in json.dumps(manifest)
    assert not (artifact_path / "verification" / "input.npy").exists()
    artifact = ArtifactLoader.load(artifact_path)
    prediction = Predictor(artifact).predict(np.zeros((2, 8), dtype=np.float64))
    assert prediction.shape == (2,)
    assert np.isfinite(prediction).all()
