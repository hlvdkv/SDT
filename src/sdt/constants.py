from __future__ import annotations

VALID_BASES = {"A", "C", "G", "U"}
BASE_TO_ID = {"A": 0, "C": 1, "G": 2, "U": 3}
PAD_TOKEN_ID = 4

CLASS_LABELS = {
    0: "none",
    1: "canonical",
    2: "tWW",
    3: "tHH",
    4: "tSS",
    5: "tWS/tSW",
    6: "tWH/tHW",
    7: "tHS/tSH",
    8: "cWW",
    9: "cHH",
    10: "cSS",
    11: "cWS/cSW",
    12: "cWH/cHW",
    13: "cHS/cSH",
}

PAIR_TYPE_ORDER = ["AA", "AC", "AG", "AU", "CC", "GC", "CU", "GG", "GU", "UU"]


def class_name(class_id: int) -> str:
    return CLASS_LABELS.get(int(class_id), f"class_{int(class_id)}")


def canonicalize_pair_type(b1: str, b2: str) -> str:
    pair = frozenset((b1.upper(), b2.upper()))
    if pair == frozenset(("A", "A")):
        return "AA"
    if pair == frozenset(("C", "C")):
        return "CC"
    if pair == frozenset(("G", "G")):
        return "GG"
    if pair == frozenset(("U", "U")):
        return "UU"
    if pair == frozenset(("A", "C")):
        return "AC"
    if pair == frozenset(("A", "G")):
        return "AG"
    if pair == frozenset(("A", "U")):
        return "AU"
    if pair == frozenset(("C", "G")):
        return "GC"
    if pair == frozenset(("C", "U")):
        return "CU"
    if pair == frozenset(("G", "U")):
        return "GU"
    return "".join(sorted([b1.upper(), b2.upper()]))

