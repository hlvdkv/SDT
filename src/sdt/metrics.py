from __future__ import annotations

import numpy as np

from .constants import canonicalize_pair_type
from .io import upper_triangle_mask


def safe_div(num: float, den: float) -> float:
    return num / (den + 1e-8)


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = safe_div(tp, tp + fp)
    r = safe_div(tp, tp + fn)
    f1 = safe_div(2 * p * r, p + r)
    return {"precision": p, "recall": r, "f1": f1}


def build_pair_type_mask(bases: list[str], accepted_types: set[str]) -> np.ndarray:
    n = len(bases)
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            if canonicalize_pair_type(bases[i], bases[j]) in accepted_types:
                mask[i, j] = True
    return mask


def evaluate_single_molecule(
    sample_id: str,
    bases: list[str],
    labels: np.ndarray,
    pred: np.ndarray,
    num_classes: int = 14,
) -> dict:
    valid = upper_triangle_mask(len(bases))
    acc_all = float((pred[valid] == labels[valid]).mean()) if valid.sum() > 0 else 0.0

    true_can = labels == 1
    pred_can = pred == 1
    can = prf(
        int(np.logical_and(pred_can, true_can)[valid].sum()),
        int(np.logical_and(pred_can, ~true_can)[valid].sum()),
        int(np.logical_and(~pred_can, true_can)[valid].sum()),
    )

    true_nc = labels > 1
    pred_nc = pred > 1
    nc = prf(
        int(np.logical_and(pred_nc, true_nc)[valid].sum()),
        int(np.logical_and(pred_nc, ~true_nc)[valid].sum()),
        int(np.logical_and(~pred_nc, true_nc)[valid].sum()),
    )

    weird_mask = build_pair_type_mask(bases, {"AU", "GC"})
    true_strict_nc = true_nc & (~weird_mask)
    pred_strict_nc = pred_nc & (~weird_mask)
    strict_nc = prf(
        int(np.logical_and(pred_strict_nc, true_strict_nc)[valid].sum()),
        int(np.logical_and(pred_strict_nc, ~true_strict_nc)[valid].sum()),
        int(np.logical_and(~pred_strict_nc, true_strict_nc)[valid].sum()),
    )

    nc_positions = np.logical_and(true_nc, valid)
    nc_class_acc = float((pred[nc_positions] == labels[nc_positions]).mean()) if nc_positions.sum() > 0 else 0.0

    per_class_f1 = {}
    f1s_all = []
    f1s_present = []
    present_classes = []
    for c in range(2, num_classes):
        true_c = labels == c
        pred_c = pred == c
        tp = int(np.logical_and(pred_c, true_c)[nc_positions].sum()) if nc_positions.sum() > 0 else 0
        fp = int(np.logical_and(pred_c, ~true_c)[nc_positions].sum()) if nc_positions.sum() > 0 else 0
        fn = int(np.logical_and(~pred_c, true_c)[nc_positions].sum()) if nc_positions.sum() > 0 else 0
        cls = prf(tp, fp, fn)
        per_class_f1[f"class_{c}_f1"] = cls["f1"]
        f1s_all.append(cls["f1"])
        if int(true_c[nc_positions].sum()) > 0:
            f1s_present.append(cls["f1"])
            present_classes.append(c)

    pred3 = np.zeros_like(pred)
    pred3[pred == 1] = 1
    pred3[pred > 1] = 2
    true3 = np.zeros_like(labels)
    true3[labels == 1] = 1
    true3[labels > 1] = 2

    confusion = {}
    for t in [0, 1, 2]:
        for p in [0, 1, 2]:
            confusion[f"conf_t{t}_p{p}"] = int(np.logical_and(true3 == t, pred3 == p)[valid].sum())

    pred_dist = {}
    for c in range(num_classes):
        pred_dist[f"pred_count_{c}"] = int((pred == c)[valid].sum())

    return {
        "sample_id": sample_id,
        "num_pairs_eval": int(valid.sum()),
        "acc_all": acc_all,
        "canonical_precision": can["precision"],
        "canonical_recall": can["recall"],
        "canonical_f1": can["f1"],
        "nc_precision": nc["precision"],
        "nc_recall": nc["recall"],
        "nc_f1": nc["f1"],
        "strict_nc_precision": strict_nc["precision"],
        "strict_nc_recall": strict_nc["recall"],
        "strict_nc_f1": strict_nc["f1"],
        "nc_class_acc": nc_class_acc,
        "nc_class_macro_f1": float(sum(f1s_all) / max(len(f1s_all), 1)),
        "nc_class_macro_f1_present": float(sum(f1s_present) / max(len(f1s_present), 1)),
        "nc_present_classes": present_classes,
        **confusion,
        **pred_dist,
        **per_class_f1,
    }


def aggregate_results(per_molecule: list[dict], num_classes: int = 14) -> dict:
    if not per_molecule:
        return {"num_molecules": 0}

    weights = np.array([x["num_pairs_eval"] for x in per_molecule], dtype=np.float64)
    weights = weights / weights.sum()

    def wavg(key: str) -> float:
        vals = np.array([x[key] for x in per_molecule], dtype=np.float64)
        return float((vals * weights).sum())

    out = {
        "num_molecules": len(per_molecule),
        "acc_all": wavg("acc_all"),
        "canonical_precision": wavg("canonical_precision"),
        "canonical_recall": wavg("canonical_recall"),
        "canonical_f1": wavg("canonical_f1"),
        "nc_precision": wavg("nc_precision"),
        "nc_recall": wavg("nc_recall"),
        "nc_f1": wavg("nc_f1"),
        "strict_nc_precision": wavg("strict_nc_precision"),
        "strict_nc_recall": wavg("strict_nc_recall"),
        "strict_nc_f1": wavg("strict_nc_f1"),
        "nc_class_acc": wavg("nc_class_acc"),
        "nc_class_macro_f1": wavg("nc_class_macro_f1"),
        "nc_class_macro_f1_present": wavg("nc_class_macro_f1_present"),
    }
    for c in range(2, num_classes):
        out[f"class_{c}_f1"] = wavg(f"class_{c}_f1")
    for t in [0, 1, 2]:
        for p in [0, 1, 2]:
            key = f"conf_t{t}_p{p}"
            out[key] = int(sum(x[key] for x in per_molecule))
    for c in range(num_classes):
        key = f"pred_count_{c}"
        out[key] = int(sum(x[key] for x in per_molecule))
    return out

