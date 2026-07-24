from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.9/3.10 without tomli installed.
    tomllib = None


def load_simple_toml(path: Path) -> dict:
    config: dict[str, dict[str, str]] = {}
    section: str | None = None
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip()
                config.setdefault(section, {})
                continue
            if "=" not in line:
                continue
            key, value = [part.strip() for part in line.split("=", 1)]
            if value.startswith('"') and value.endswith('"'):
                value = value[1:-1]
            target = config.setdefault(section or "default", {})
            target[key] = value
    return config


def load_config(path: Path | None) -> dict:
    if path is None:
        default = Path("config/sdt.toml")
        path = default if default.exists() else None
    if path is None:
        return {}
    if tomllib is not None:
        with path.open("rb") as f:
            return tomllib.load(f)
    return load_simple_toml(path)


def config_get(config: dict, section: str, key: str, default=None):
    return config.get(section, {}).get(key, default)


MODEL_ALIASES = {
    "core": "core",
    "sdt-core": "core",
    "SDT-Core": "core",
    "rinalmo": "rinalmo",
    "sdt-rinalmo": "rinalmo",
    "SDT-RiNALMo": "rinalmo",
}


def add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=None, help="TOML config file.")
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_ALIASES),
        default=None,
        help="Model variant: SDT-Core or SDT-RiNALMo.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint .pt file.")
    parser.add_argument("--device", default=None, help="auto, cpu, cuda, mps.")
    parser.add_argument("--max-files", type=int, default=None, help="Limit number of molecules.")


def resolve_model_args(args: argparse.Namespace, config: dict) -> tuple[str, Path, str]:
    model = MODEL_ALIASES[args.model or config_get(config, "prediction", "model", "SDT-Core")]
    device = args.device or config_get(config, "prediction", "device", "auto")
    checkpoint = args.checkpoint
    if checkpoint is None:
        key = "rinalmo_checkpoint" if model == "rinalmo" else "core_checkpoint"
        checkpoint = Path(config_get(config, "paths", key, ""))
    if not checkpoint:
        raise SystemExit("--checkpoint is required, or set it in config/sdt.toml")
    return model, Path(checkpoint), device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sdt",
        description="Predict and evaluate noncanonical RNA base-pair classes.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    predict = sub.add_parser("predict", help="Run inference on FASTA, .idx, or an idxs/ directory.")
    add_common_model_args(predict)
    predict.add_argument("--input", type=Path, required=True, help="FASTA, .idx, or directory with idxs/.")
    predict.add_argument("--output", type=Path, default=None, help="Output directory.")

    evaluate = sub.add_parser("evaluate", help="Run inference and metrics on idxs/ + matrices/.")
    add_common_model_args(evaluate)
    evaluate.add_argument("--evaluation-dir", type=Path, required=True, help="Directory with idxs/ and matrices/.")
    evaluate.add_argument("--output", type=Path, default=None, help="Output directory.")
    evaluate.add_argument("--num-classes", type=int, default=14)

    convert = sub.add_parser(
        "convert-rnapdbee",
        help="Convert RNApdbee CT + canonical/non-canonical CSV files to .idx/.amt.",
    )
    convert.add_argument("--sample_id", required=True)
    convert.add_argument("--ct", type=Path, required=True)
    convert.add_argument("--canonical_csv", type=Path, required=True)
    convert.add_argument("--noncanonical_csv", type=Path, required=True)
    convert.add_argument("--output_dir", type=Path, required=True)
    convert.add_argument("--chain", default="A")
    convert.add_argument("--keep_all_ct", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(getattr(args, "config", None))

    if args.command == "predict":
        from .runner import run_prediction

        model, checkpoint, device = resolve_model_args(args, config)
        output = args.output or Path(config_get(config, "paths", "prediction_output_dir", "outputs/predictions"))
        summary = run_prediction(
            model_kind=model,
            checkpoint=checkpoint,
            input_path=args.input,
            output_dir=Path(output),
            device=device,
            max_files=args.max_files,
        )
    elif args.command == "evaluate":
        from .runner import run_evaluation

        model, checkpoint, device = resolve_model_args(args, config)
        output = args.output or Path(config_get(config, "paths", "evaluation_output_dir", "outputs/evaluations"))
        summary = run_evaluation(
            model_kind=model,
            checkpoint=checkpoint,
            evaluation_dir=args.evaluation_dir,
            output_dir=Path(output),
            device=device,
            max_files=args.max_files,
            num_classes=args.num_classes,
        )
    elif args.command == "convert-rnapdbee":
        from .converters.rnapdbee import convert_rnapdbee

        summary = convert_rnapdbee(
            sample_id=args.sample_id,
            ct_path=args.ct,
            canonical_csv=args.canonical_csv,
            noncanonical_csv=args.noncanonical_csv,
            output_dir=args.output_dir,
            chain=args.chain,
            keep_all_ct=args.keep_all_ct,
        )
    else:
        parser.error(f"Unknown command: {args.command}")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
