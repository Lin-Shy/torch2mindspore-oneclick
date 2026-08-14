from __future__ import annotations

from pathlib import Path
from typing import Any

from .artifact_writer import write_artifact
from .discovery import discover
from .mapping import map_parameters
from .mindspore_models import build_mindspore_model
from .source_schema import SourceData, validate_source
from .validator import strict_load_source, verify_networks


def inspect_source(checkpoint: str | Path) -> SourceData:
    bundle = discover(checkpoint)
    source = validate_source(bundle)
    strict_load_source(source)
    return source


def convert_checkpoint(
    checkpoint: str | Path,
    *,
    output: str | Path = "outputs",
) -> tuple[Path, dict[str, Any]]:
    import mindspore as ms

    if ms.get_context("device_target") != "CPU":
        ms.set_device("CPU")
    source = validate_source(discover(checkpoint))
    source_model = strict_load_source(source)
    mindspore_model = build_mindspore_model(source.model_spec)
    mapping_report = map_parameters(source.checkpoint["state_dict"], source.model_spec, mindspore_model)
    verification = verify_networks(source_model, mindspore_model, source.model_spec)
    return write_artifact(
        source,
        mindspore_model,
        mapping_report,
        verification,
        output_root=Path(output),
    )
