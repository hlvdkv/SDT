#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


LW_TO_CLASS = {
    "tWW": 2,
    "tHH": 3,
    "tSS": 4,
    "tWS": 5,
    "tSW": 5,
    "tWH": 6,
    "tHW": 6,
    "tHS": 7,
    "tSH": 7,
    "cWW": 8,
    "cHH": 9,
    "cSS": 10,
    "cWS": 11,
    "cSW": 11,
    "cWH": 12,
    "cHW": 12,
    "cHS": 13,
    "cSH": 13,
}

VALID_BASES = {"A", "C", "G", "U"}
PAIR_RE = re.compile(
    r"([A-Za-z0-9]+)\.([A-Za-z])(-?\d+)\s*-\s*([A-Za-z0-9]+)\.([A-Za-z])(-?\d+)"
)


@dataclass(frozen=True)
class CTResidue:
    ct_index: int
    base: str
    prev_index: int
    next_index: int
    pair_index: int
    residue_number: int


@dataclass(frozen=True)
class Interaction:
    chain_i: str
    residue_i: int
    base_i: str
    chain_j: str
    residue_j: int
    base_j: str
    class_id: int
    lw: str


def normalize_base(base: str) -> str:
    base = base.upper().replace("T", "U")
    if base not in VALID_BASES:
        raise ValueError(f"Invalid RNA base: {base}")
    return base


def read_ct(ct_path: Path) -> list[CTResidue]:
    residues: list[CTResidue] = []
    with ct_path.open("r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        raise ValueError(f"Empty CT file: {ct_path}")

    try:
        expected_n = int(lines[0].split()[0])
    except ValueError as exc:
        raise ValueError(f"First CT line must start with sequence length: {lines[0]}") from exc

    for line_no, line in enumerate(lines[1:], start=2):
        parts = line.split()
        if len(parts) < 6:
            raise ValueError(f"CT line {line_no} has fewer than 6 columns: {line}")
        try:
            ct_index = int(parts[0])
            prev_index = int(parts[2])
            next_index = int(parts[3])
            pair_index = int(parts[4])
            residue_number = int(parts[5])
        except ValueError as exc:
            raise ValueError(f"CT line {line_no} has non-integer index columns: {line}") from exc

        residues.append(
            CTResidue(
                ct_index=ct_index,
                base=normalize_base(parts[1]),
                prev_index=prev_index,
                next_index=next_index,
                pair_index=pair_index,
                residue_number=residue_number,
            )
        )

    if len(residues) != expected_n:
        raise ValueError(f"CT has {len(residues)} residue rows, expected {expected_n}")
    expected_indices = list(range(1, expected_n + 1))
    observed_indices = [r.ct_index for r in residues]
    if observed_indices != expected_indices:
        raise ValueError("CT residue indices must be consecutive starting from 1")
    return residues


def parse_pair(pair_string: str) -> tuple[str, int, str, str, int, str]:
    match = PAIR_RE.search(pair_string)
    if not match:
        raise ValueError(f"Cannot parse base pair: {pair_string}")

    chain_i, base_i, residue_i, chain_j, base_j, residue_j = match.groups()
    return (
        chain_i,
        int(residue_i),
        normalize_base(base_i),
        chain_j,
        int(residue_j),
        normalize_base(base_j),
    )


def read_interaction_csv(csv_path: Path, canonical: bool) -> list[Interaction]:
    if csv_path is None or not csv_path.exists():
        return []

    interactions: list[Interaction] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row_no, row in enumerate(reader, start=2):
            pair_string = row.get("Base-pair", "")
            chain_i, residue_i, base_i, chain_j, residue_j, base_j = parse_pair(pair_string)
            lw = row.get("Leontis-Westhof", "").strip()
            if canonical:
                class_id = 1
            else:
                if lw not in LW_TO_CLASS:
                    raise ValueError(f"Unknown Leontis-Westhof class '{lw}' at {csv_path}:{row_no}")
                class_id = LW_TO_CLASS[lw]

            interactions.append(
                Interaction(
                    chain_i=chain_i,
                    residue_i=residue_i,
                    base_i=base_i,
                    chain_j=chain_j,
                    residue_j=residue_j,
                    base_j=base_j,
                    class_id=class_id,
                    lw=lw,
                )
            )
    return interactions


def choose_default_chain(interactions: list[Interaction], fallback: str) -> str:
    chains = Counter()
    for item in interactions:
        chains[item.chain_i] += 1
        chains[item.chain_j] += 1
    if not chains:
        return fallback
    return chains.most_common(1)[0][0]


def trim_leading_unpaired(residues: list[CTResidue], interactions: list[Interaction]) -> list[CTResidue]:
    interacting_residues = {item.residue_i for item in interactions} | {item.residue_j for item in interactions}
    first_keep = 0
    for idx, residue in enumerate(residues):
        if residue.pair_index != 0 or residue.residue_number in interacting_residues:
            first_keep = idx
            break
    return residues[first_keep:]


def validate_interaction_bases(residue_by_number: dict[int, CTResidue], interactions: list[Interaction]) -> None:
    for item in interactions:
        for residue_number, expected_base in (
            (item.residue_i, item.base_i),
            (item.residue_j, item.base_j),
        ):
            residue = residue_by_number.get(residue_number)
            if residue is None:
                continue
            if residue.base != expected_base:
                raise ValueError(
                    f"Base mismatch for residue {residue_number}: CT has {residue.base}, "
                    f"CSV has {expected_base}"
                )


def build_amt(residues: list[CTResidue], interactions: list[Interaction]) -> np.ndarray:
    local_index = {residue.residue_number: idx for idx, residue in enumerate(residues)}
    amt = np.zeros((len(residues), len(residues)), dtype=np.int16)

    for item in interactions:
        if item.residue_i not in local_index or item.residue_j not in local_index:
            continue
        i = local_index[item.residue_i]
        j = local_index[item.residue_j]
        existing = int(amt[i, j])
        if existing != 0 and existing != item.class_id:
            print(f"[WARN] Overwriting pair ({item.residue_i}, {item.residue_j}): {existing} -> {item.class_id}")
        amt[i, j] = item.class_id
        amt[j, i] = item.class_id
    return amt


def write_idx(idx_path: Path, residues: list[CTResidue], chain: str) -> None:
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    with idx_path.open("w", encoding="utf-8") as f:
        for local_idx, residue in enumerate(residues, start=1):
            f.write(f"{local_idx},{chain}.{residue.base}{residue.residue_number}\n")


def write_amt(amt_path: Path, amt: np.ndarray) -> None:
    amt_path.parent.mkdir(parents=True, exist_ok=True)
    with amt_path.open("w", encoding="utf-8") as f:
        for row in amt:
            f.write(",".join(str(int(value)) for value in row) + "\n")


def convert_rnapdbee(
    sample_id: str,
    ct_path: Path,
    canonical_csv: Path,
    noncanonical_csv: Path,
    output_dir: Path,
    chain: str = "A",
    keep_all_ct: bool = False,
) -> dict:
    residues = read_ct(ct_path)
    canonical = read_interaction_csv(canonical_csv, canonical=True)
    noncanonical = read_interaction_csv(noncanonical_csv, canonical=False)
    interactions = canonical + noncanonical

    residue_by_number = {residue.residue_number: residue for residue in residues}
    validate_interaction_bases(residue_by_number, interactions)

    if not keep_all_ct:
        residues = trim_leading_unpaired(residues, interactions)

    chain = choose_default_chain(interactions, fallback=chain)
    amt = build_amt(residues, interactions)

    idx_path = output_dir / "idxs" / f"{sample_id}.idx"
    amt_path = output_dir / "matrices" / f"{sample_id}.amt"
    write_idx(idx_path, residues, chain)
    write_amt(amt_path, amt)

    return {
        "mode": "convert-rnapdbee",
        "sample_id": sample_id,
        "idx_path": str(idx_path),
        "amt_path": str(amt_path),
        "sequence_length": len(residues),
        "canonical_pairs": len(canonical),
        "noncanonical_pairs": len(noncanonical),
        "kept_full_ct": bool(keep_all_ct),
    }


def main() -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Convert RNApdbee CT + canonical/non-canonical CSV files to SDT .idx and .amt."
    )
    parser.add_argument("--sample_id", required=True)
    parser.add_argument("--ct", type=Path, required=True, help="RNApdbee .ct file")
    parser.add_argument("--canonical_csv", type=Path, required=True)
    parser.add_argument("--noncanonical_csv", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--chain", default="A")
    parser.add_argument("--keep_all_ct", action="store_true")
    args = parser.parse_args()
    print(json.dumps(convert_rnapdbee(
        sample_id=args.sample_id,
        ct_path=args.ct,
        canonical_csv=args.canonical_csv,
        noncanonical_csv=args.noncanonical_csv,
        output_dir=args.output_dir,
        chain=args.chain,
        keep_all_ct=args.keep_all_ct,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
