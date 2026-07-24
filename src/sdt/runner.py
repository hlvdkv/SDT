from __future__ import annotations

import json
from pathlib import Path

from .inference import load_model, predict_sequence
from .io import (
    RNASample,
    load_samples,
    write_dbseq,
    write_helix,
    write_noncanonical_csv,
    write_pairwise_csv,
)
from .metrics import aggregate_results, evaluate_single_molecule


def write_prediction_outputs(output_dir: Path, sample: RNASample, pred, scores) -> None:
    write_pairwise_csv(
        output_dir / "pairwise_predictions" / f"{sample.sample_id}.csv",
        sample.sample_id,
        sample.bases,
        pred,
        scores,
        true=sample.labels,
    )
    write_noncanonical_csv(
        output_dir / "noncanonical_predictions" / f"{sample.sample_id}.csv",
        sample.sample_id,
        sample.bases,
        pred,
        scores,
    )
    write_dbseq(
        output_dir / "dbseq_predictions" / f"{sample.sample_id}.dbseq",
        sample.sample_id,
        sample.bases,
        pred,
        scores,
    )
    write_helix(
        output_dir / "helix_outputs" / f"{sample.sample_id}.helix",
        sample.bases,
        pred,
        true=sample.labels,
    )


def run_prediction(
    model_kind: str,
    checkpoint: Path,
    input_path: Path,
    output_dir: Path,
    device: str = "auto",
    max_files: int | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = load_samples(input_path, require_labels=False)
    if max_files is not None:
        samples = samples[:max_files]

    loaded = load_model(model_kind, checkpoint, device_name=device)
    skipped: list[dict] = []
    processed = 0

    for sample in samples:
        try:
            pred, scores = predict_sequence(loaded, sample.bases)
            write_prediction_outputs(output_dir, sample, pred, scores)
            processed += 1
        except Exception as exc:
            skipped.append({"sample_id": sample.sample_id, "reason": repr(exc)})

    summary = {
        "mode": "predict",
        "model_kind": model_kind,
        "checkpoint": str(checkpoint),
        "input": str(input_path),
        "output_dir": str(output_dir),
        "num_processed": processed,
        "num_skipped": len(skipped),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "skipped.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
    return summary


def run_evaluation(
    model_kind: str,
    checkpoint: Path,
    evaluation_dir: Path,
    output_dir: Path,
    device: str = "auto",
    max_files: int | None = None,
    num_classes: int = 14,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = load_samples(evaluation_dir, require_labels=True)
    if max_files is not None:
        samples = samples[:max_files]

    loaded = load_model(model_kind, checkpoint, device_name=device)
    per_molecule: list[dict] = []
    skipped: list[dict] = []

    for sample in samples:
        try:
            pred, scores = predict_sequence(loaded, sample.bases)
            write_prediction_outputs(output_dir, sample, pred, scores)
            per_molecule.append(
                evaluate_single_molecule(
                    sample_id=sample.sample_id,
                    bases=sample.bases,
                    labels=sample.labels,
                    pred=pred,
                    num_classes=num_classes,
                )
            )
        except Exception as exc:
            skipped.append({"sample_id": sample.sample_id, "reason": repr(exc)})

    summary = aggregate_results(per_molecule, num_classes=num_classes)
    summary.update(
        {
            "mode": "evaluate",
            "model_kind": model_kind,
            "checkpoint": str(checkpoint),
            "evaluation_dir": str(evaluation_dir),
            "output_dir": str(output_dir),
            "num_skipped": len(skipped),
        }
    )

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output_dir / "per_molecule.jsonl").open("w", encoding="utf-8") as f:
        for row in per_molecule:
            f.write(json.dumps(row) + "\n")
    (output_dir / "skipped.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
    return summary
