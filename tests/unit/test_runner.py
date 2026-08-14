from __future__ import annotations

from pathlib import Path

from torch2mindspore import runner


def test_runner_accepts_exactly_one_checkpoint_path(capsys) -> None:
    assert runner.main([]) == 2
    assert runner.main(["one.pt", "two.pt"]) == 2
    assert "只提供一个" in capsys.readouterr().err


def test_runner_has_one_fixed_safe_configuration(monkeypatch, capsys, tmp_path: Path) -> None:
    manifest = {
        "identity": {
            "scene": "city1",
            "target": "arrival",
            "model_family": "dnn",
            "suite_name": "city1-arrival-dnn-cv",
            "fold_index": 1,
            "dataset_fingerprint": "fixture",
        },
        "validation": {"max_abs_error": 1.25e-7, "max_rel_error": 2.5e-6},
        "deployable": True,
    }
    captured: dict[str, object] = {}

    def fake_convert(checkpoint, **kwargs):
        captured["checkpoint"] = checkpoint
        captured.update(kwargs)
        return Path("C:/outputs/artifact"), manifest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "convert_checkpoint", fake_convert)
    assert runner.main(["C:/models/fold-01/checkpoint_best.pt"]) == 0
    assert captured == {
        "checkpoint": "C:/models/fold-01/checkpoint_best.pt",
        "output": tmp_path / "outputs",
    }
    output = capsys.readouterr().out
    assert "转换成功" in output
    assert "模型：city1 / arrival / dnn / fold-01" in output
    assert "验证：通过" in output
