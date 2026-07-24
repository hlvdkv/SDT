from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
import torch

from .constants import BASE_TO_ID
from .models.core import RNAPairwiseModel


@dataclass
class LoadedModel:
    kind: str
    model: torch.nn.Module
    device: torch.device
    tokenizer: object | None = None
    max_length: int | None = None
    num_classes: int = 14


def pick_device(device_name: str = "auto") -> torch.device:
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_name)


def load_core_model(checkpoint_path: Path, device: torch.device) -> LoadedModel:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    num_classes = int(args.get("num_classes", 14))
    model = RNAPairwiseModel(
        num_classes=num_classes,
        d_model=args.get("d_model", 256),
        nhead=args.get("nhead", 8),
        num_layers=args.get("num_layers", 4),
        dim_feedforward=args.get("dim_feedforward", 512),
        dropout=args.get("dropout", 0.1),
        max_len=args.get("max_len", 1024),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return LoadedModel(kind="core", model=model, device=device, num_classes=num_classes)


def load_rinalmo_model(checkpoint_path: Path, device: torch.device) -> LoadedModel:
    cache_root = Path(os.environ.get("SDT_CACHE_DIR", ".cache/sdt")).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_root / "transformers"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    for key in ("HF_HOME", "TRANSFORMERS_CACHE", "MPLCONFIGDIR"):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    try:
        from multimolecule import RnaTokenizer
        from .models.rinalmo import RNAPairwiseRiNALMo
    except Exception as exc:
        raise ImportError(
            "RiNALMo inference requires the optional multimolecule dependency. "
            "Install it with: pip install -e '.[rinalmo]'"
        ) from exc

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    model_name = args.get("model_name", "multimolecule/rinalmo-mega")
    max_length = int(args.get("max_length", 1024))
    num_classes = int(args.get("num_classes", 14))
    model = RNAPairwiseRiNALMo(
        model_name=model_name,
        num_classes=num_classes,
        dropout=args.get("dropout", 0.1),
        freeze_backbone=False,
    ).to(device)
    state_dict = ckpt["model_state_dict"]
    embedding_key = "backbone.embeddings.word_embeddings.weight"
    if embedding_key in state_dict:
        checkpoint_vocab_size = int(state_dict[embedding_key].shape[0])
        current_embeddings = model.backbone.get_input_embeddings()
        current_vocab_size = int(current_embeddings.weight.shape[0])
        if checkpoint_vocab_size != current_vocab_size:
            model.backbone.resize_token_embeddings(checkpoint_vocab_size)

    model.load_state_dict(state_dict)
    model.eval()
    tokenizer = RnaTokenizer.from_pretrained(model_name)
    return LoadedModel(
        kind="rinalmo",
        model=model,
        device=device,
        tokenizer=tokenizer,
        max_length=max_length,
        num_classes=num_classes,
    )


def load_model(kind: str, checkpoint_path: Path, device_name: str = "auto") -> LoadedModel:
    device = pick_device(device_name)
    if kind == "core":
        return load_core_model(checkpoint_path, device)
    if kind == "rinalmo":
        return load_rinalmo_model(checkpoint_path, device)
    raise ValueError(f"Unknown model kind: {kind}")


@torch.no_grad()
def predict_sequence(loaded: LoadedModel, bases: list[str]) -> tuple[np.ndarray, np.ndarray]:
    if loaded.kind == "core":
        seq_ids = torch.tensor([[BASE_TO_ID[b] for b in bases]], dtype=torch.long, device=loaded.device)
        attention_mask = torch.ones_like(seq_ids, dtype=torch.bool, device=loaded.device)
        logits = loaded.model(input_ids=seq_ids, attention_mask=attention_mask)[0]
        probs = torch.softmax(logits, dim=-1)
        scores, pred = torch.max(probs, dim=-1)
        return pred.cpu().numpy(), scores.cpu().numpy()

    if loaded.kind == "rinalmo":
        if loaded.tokenizer is None or loaded.max_length is None:
            raise ValueError("Loaded RiNALMo model is missing tokenizer metadata")
        sequence = "".join(bases)
        tok = loaded.tokenizer(
            sequence,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=loaded.max_length,
        )
        input_ids = tok["input_ids"].to(loaded.device)
        attention_mask = tok["attention_mask"].bool().to(loaded.device)
        logits = loaded.model(input_ids=input_ids, attention_mask=attention_mask)[0]
        probs = torch.softmax(logits, dim=-1)
        scores, pred = torch.max(probs, dim=-1)

        length = len(sequence)
        token_length = pred.shape[0]
        if length + 2 > token_length:
            raise ValueError(f"Sequence length {length} does not fit tokenized length {token_length}")
        sl = slice(1, 1 + length)
        return pred[sl, sl].cpu().numpy(), scores[sl, sl].cpu().numpy()

    raise ValueError(f"Unknown loaded model kind: {loaded.kind}")
