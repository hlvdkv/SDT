from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .constants import VALID_BASES, canonicalize_pair_type, class_name

IDX_INDEX_RE = re.compile(r"^\s*(\d+)\s*,\s*(.+?)\s*$")
IDX_CHAIN_BASE_RE = re.compile(r"^([A-Za-z0-9]+)\.([A-Za-z])(-?\d+)$")
IDX_BASE_POS_RE = re.compile(r"^([A-Za-z])\.-?\d+$")


@dataclass(frozen=True)
class RNASample:
    sample_id: str
    bases: list[str]
    labels: np.ndarray | None = None

    @property
    def sequence(self) -> str:
        return "".join(self.bases)


def normalize_base(base: str) -> str:
    base = base.upper().replace("T", "U")
    if base not in VALID_BASES:
        raise ValueError(f"Invalid RNA base: {base}")
    return base


def parse_idx(idx_path: Path) -> list[str]:
    if not idx_path.exists():
        raise FileNotFoundError(f"Missing idx file: {idx_path}")
    if idx_path.stat().st_size == 0:
        raise ValueError(f"Empty idx file: {idx_path}")

    bases: list[str] = []
    observed_indices: list[int] = []

    with idx_path.open("r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    for lineno, line in enumerate(lines, start=1):
        match = IDX_INDEX_RE.match(line)
        if not match:
            raise ValueError(f"Invalid idx format at line {lineno}: {line}")
        observed_indices.append(int(match.group(1)))

        residue = match.group(2)
        chain_base = IDX_CHAIN_BASE_RE.match(residue)
        base_pos = IDX_BASE_POS_RE.match(residue)
        if chain_base:
            base = chain_base.group(2)
        elif base_pos:
            base = base_pos.group(1)
        else:
            raise ValueError(f"Invalid idx residue format at line {lineno}: {line}")
        bases.append(normalize_base(base))

    expected = list(range(1, len(lines) + 1))
    if observed_indices != expected:
        raise ValueError("idx indices must be consecutive starting from 1")
    return bases


def parse_amt(amt_path: Path, expected_n: int | None = None) -> np.ndarray:
    if not amt_path.exists():
        raise FileNotFoundError(f"Missing amt file: {amt_path}")
    if amt_path.stat().st_size == 0:
        raise ValueError(f"Empty amt file: {amt_path}")

    rows: list[list[int]] = []
    with amt_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append([int(x.strip()) for x in line.split(",")])
            except ValueError as exc:
                raise ValueError(f"amt line {lineno} has non-integer values") from exc

    if expected_n is not None:
        if len(rows) != expected_n:
            raise ValueError(f"amt rows={len(rows)}, expected={expected_n}")
        for lineno, row in enumerate(rows, start=1):
            if len(row) != expected_n:
                raise ValueError(f"amt row {lineno} cols={len(row)}, expected={expected_n}")

    return np.array(rows, dtype=np.int16)


def parse_fasta(path: Path) -> list[RNASample]:
    records: list[RNASample] = []
    current_id: str | None = None
    chunks: list[str] = []

    def flush() -> None:
        nonlocal current_id, chunks
        if current_id is None:
            return
        sequence = "".join(chunks).replace(" ", "").replace("\t", "")
        bases = [normalize_base(ch) for ch in sequence]
        records.append(RNASample(sample_id=current_id, bases=bases))
        chunks = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                current_id = line[1:].strip().split()[0] or path.stem
            else:
                if current_id is None:
                    current_id = path.stem
                chunks.append(line)
    flush()

    if not records:
        raise ValueError(f"No FASTA records found in {path}")
    return records


def load_samples(input_path: Path, require_labels: bool = False) -> list[RNASample]:
    input_path = input_path.expanduser()

    if input_path.is_dir():
        idx_dir = input_path / "idxs" if (input_path / "idxs").is_dir() else input_path
        mat_dir = input_path / "matrices"
        idx_files = sorted(idx_dir.glob("*.idx"))
        if not idx_files:
            raise FileNotFoundError(f"No .idx files found in {idx_dir}")

        samples = []
        for idx_path in idx_files:
            bases = parse_idx(idx_path)
            labels = None
            amt_path = mat_dir / f"{idx_path.stem}.amt"
            if amt_path.exists():
                labels = parse_amt(amt_path, expected_n=len(bases))
            elif require_labels:
                raise FileNotFoundError(f"Missing label matrix: {amt_path}")
            samples.append(RNASample(sample_id=idx_path.stem, bases=bases, labels=labels))
        return samples

    suffix = input_path.suffix.lower()
    if suffix == ".idx":
        labels_path = input_path.with_suffix(".amt")
        labels = parse_amt(labels_path) if labels_path.exists() else None
        if require_labels and labels is None:
            raise FileNotFoundError(f"Missing label matrix: {labels_path}")
        bases = parse_idx(input_path)
        if labels is not None and labels.shape != (len(bases), len(bases)):
            raise ValueError(f"Label matrix shape {labels.shape} does not match {len(bases)} bases")
        return [RNASample(sample_id=input_path.stem, bases=bases, labels=labels)]

    if suffix in {".fa", ".fasta", ".fna"}:
        if require_labels:
            raise ValueError("FASTA input does not contain ground-truth labels")
        return parse_fasta(input_path)

    raise ValueError(f"Unsupported input path: {input_path}")


def upper_triangle_mask(n: int) -> np.ndarray:
    return np.triu(np.ones((n, n), dtype=bool), k=1)


def write_pairwise_csv(
    output_path: Path,
    sample_id: str,
    bases: list[str],
    pred: np.ndarray,
    scores: np.ndarray,
    true: np.ndarray | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    has_true = true is not None
    header = [
        "sample_id",
        "i",
        "j",
        "base_i",
        "base_j",
        "pair_type",
        "pred_class",
        "pred_class_name",
        "pred_is_nc",
        "confidence",
    ]
    if has_true:
        header.extend(["true_class", "true_class_name", "true_is_nc"])

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(len(bases)):
            for j in range(i + 1, len(bases)):
                pred_class = int(pred[i, j])
                row = [
                    sample_id,
                    i + 1,
                    j + 1,
                    bases[i],
                    bases[j],
                    canonicalize_pair_type(bases[i], bases[j]),
                    pred_class,
                    class_name(pred_class),
                    int(pred_class > 1),
                    f"{float(scores[i, j]):.6f}",
                ]
                if has_true:
                    true_class = int(true[i, j])
                    row.extend([true_class, class_name(true_class), int(true_class > 1)])
                writer.writerow(row)


def write_noncanonical_csv(
    output_path: Path,
    sample_id: str,
    bases: list[str],
    pred: np.ndarray,
    scores: np.ndarray,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_id",
            "i",
            "j",
            "base_i",
            "base_j",
            "pair_type",
            "nc_class",
            "nc_class_name",
            "confidence",
        ])
        for i in range(len(bases)):
            for j in range(i + 1, len(bases)):
                pred_class = int(pred[i, j])
                if pred_class <= 1:
                    continue
                writer.writerow([
                    sample_id,
                    i + 1,
                    j + 1,
                    bases[i],
                    bases[j],
                    canonicalize_pair_type(bases[i], bases[j]),
                    pred_class,
                    class_name(pred_class),
                    f"{float(scores[i, j]):.6f}",
                ])


def write_dbseq(
    output_path: Path,
    sample_id: str,
    bases: list[str],
    pred: np.ndarray,
    scores: np.ndarray,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sequence = "".join(bases)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("# SDT DBSEQ-like prediction v1\n")
        f.write(f">{sample_id}\n")
        f.write(sequence + "\n")
        f.write("# noncanonical_pairs: i j base_i base_j pair_type class_id class_name confidence\n")
        for i in range(len(bases)):
            for j in range(i + 1, len(bases)):
                pred_class = int(pred[i, j])
                if pred_class <= 1:
                    continue
                f.write(
                    f"{i + 1} {j + 1} {bases[i]} {bases[j]} "
                    f"{canonicalize_pair_type(bases[i], bases[j])} "
                    f"{pred_class} {class_name(pred_class)} {float(scores[i, j]):.6f}\n"
                )


def iter_predicted_helix_rows(
    bases: list[str],
    pred: np.ndarray,
    true: np.ndarray | None = None,
) -> Iterable[tuple[int, int, str, float]]:
    for i in range(len(bases)):
        for j in range(i + 1, len(bases)):
            pred_class = int(pred[i, j])
            true_class = int(true[i, j]) if true is not None else 0

            if true is None:
                if pred_class > 1:
                    yield i + 1, j + 1, f"PredictedNonCanonical:{class_name(pred_class)}", 1.0
                continue

            if true_class > 1 or pred_class > 1:
                if pred_class > 1 and true_class > 1:
                    label = f"PredictedGoodNonCanonical:{class_name(pred_class)}"
                elif pred_class > 1 and true_class <= 1:
                    label = f"PredictedBadNonCanonical:{class_name(pred_class)}"
                elif pred_class <= 1 and true_class > 1:
                    label = f"NotPredictedNonCanonical:{class_name(true_class)}"
                else:
                    continue
                yield i + 1, j + 1, label, 1.0


def write_helix(
    output_path: Path,
    bases: list[str],
    pred: np.ndarray,
    true: np.ndarray | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for i, j, label, weight in iter_predicted_helix_rows(bases, pred, true):
            f.write(f"{i},{j},{label},{weight}\n")
