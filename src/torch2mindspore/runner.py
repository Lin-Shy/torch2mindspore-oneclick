from __future__ import annotations

import sys
from pathlib import Path

from .converter import convert_checkpoint
from .errors import ConverterError


def _run(checkpoint: str) -> None:
    artifact, manifest = convert_checkpoint(
        checkpoint,
        output=Path.cwd() / "outputs",
    )
    identity = manifest["identity"]
    validation = manifest["validation"]
    print()
    print("转换成功")
    print(
        f"模型：{identity['scene']} / {identity['target']} / {identity['model_family']} / "
        f"fold-{identity['fold_index']:02d}"
    )
    print(f"输出：{artifact}")
    print(
        f"验证：通过（最大绝对误差 {validation['max_abs_error']:.9g}，最大相对误差 {validation['max_rel_error']:.9g}）"
    )


def main(argv: list[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    if len(values) != 1:
        print("请只提供一个 checkpoint_best.pt 路径。", file=sys.stderr)
        return 2
    try:
        _run(values[0])
        return 0
    except ConverterError as exc:
        print(f"转换失败：{exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
