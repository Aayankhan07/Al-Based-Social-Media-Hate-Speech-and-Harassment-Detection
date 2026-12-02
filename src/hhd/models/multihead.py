"""Shared-encoder multi-head fast-tier model (docs/06-model-plan.md, "Fast-tier design").

Six heads sit on one ``AutoModel`` encoder: ``hate3`` (3-way softmax), ``toxic``
(sigmoid), ``harass_type`` (4 sigmoids), ``target`` (10 sigmoids), ``severity``
(4-way softmax) and ``rationale`` (per-token sigmoid). Training rows may label
any subset of heads; ``compute_loss`` masks the rest.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from transformers import (
    AutoConfig,
    AutoModel,
    PretrainedConfig,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
)

from hhd.schemas import HARASS_TYPES, HATE3_LABELS, SEVERITY_LEVELS, TARGET_GROUPS

HEAD_SIZES: dict[str, int] = {
    "hate3": len(HATE3_LABELS),
    "toxic": 1,
    "harass_type": len(HARASS_TYPES),
    "target": len(TARGET_GROUPS),
    "severity": len(SEVERITY_LEVELS),
    "rationale": 1,
}
HEAD_ORDER: tuple[str, ...] = tuple(HEAD_SIZES)
SOFTMAX_HEADS: frozenset[str] = frozenset({"hate3", "severity"})
TOKEN_HEADS: frozenset[str] = frozenset({"rationale"})
DEFAULT_HEAD_WEIGHTS: dict[str, float] = {
    "hate3": 1.0,
    "toxic": 0.5,
    "harass_type": 0.5,
    "target": 0.5,
    "severity": 0.5,
    "rationale": 0.3,
}
CONFIG_NAME = "multihead_config.json"
HEADS_NAME = "heads.pt"
ENCODER_SUBDIR = "encoder"


class MultiHeadModel(nn.Module):
    """Shared encoder plus six task heads."""

    def __init__(
        self,
        encoder: nn.Module,
        *,
        dropout: float = 0.1,
        head_weights: dict[str, float] | None = None,
        model_version: str = "fast-0.1.0",
        class_weights: dict[str, list[float]] | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.hidden_size = int(encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.dropout_p = dropout
        self.model_version = model_version
        self.head_weights = dict(DEFAULT_HEAD_WEIGHTS, **(head_weights or {}))
        self.class_weights = class_weights or {}
        self.heads = nn.ModuleDict({name: nn.Linear(self.hidden_size, size) for name, size in HEAD_SIZES.items()})

    # ------------------------------------------------------------------ build
    @classmethod
    def from_config(cls, config: PretrainedConfig, **kwargs: Any) -> MultiHeadModel:
        return cls(AutoModel.from_config(config), **kwargs)

    @classmethod
    def from_encoder_name(cls, name: str, **kwargs: Any) -> MultiHeadModel:
        return cls(AutoModel.from_pretrained(name), **kwargs)

    # ---------------------------------------------------------------- forward
    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> dict[str, Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = self.dropout(hidden[:, 0])
        tokens = self.dropout(hidden)
        out: dict[str, Tensor] = {}
        for name, head in self.heads.items():
            out[name] = head(tokens) if name in TOKEN_HEADS else head(pooled)
        return out

    # ------------------------------------------------------------------- loss
    def compute_loss(
        self,
        outputs: dict[str, Tensor],
        labels: dict[str, Tensor],
        masks: dict[str, Tensor],
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Weighted sum of per-head losses over rows whose ``masks[head]`` is 1.

        ``labels``: ``hate3``/``severity`` are class indices ``(B,)``, ``toxic`` is
        ``(B,)`` float, ``harass_type``/``target`` are multi-hot ``(B, k)``, ``rationale``
        is ``(B, T)`` float. ``masks[head]`` is ``(B,)`` with 1 where the row is labelled.
        Normalised by the number of heads with at least one labelled row.
        """
        device = next(iter(outputs.values())).device
        total = torch.zeros((), device=device)
        active = 0
        for name in HEAD_ORDER:
            if name not in labels or name not in masks:
                continue
            mask = masks[name].to(device=device, dtype=torch.float32)
            n = mask.sum()
            if n.item() == 0:
                continue
            per_row = self._head_loss(name, outputs[name], labels[name].to(device), attention_mask)
            head_loss = (per_row * mask).sum() / n
            total = total + self.head_weights.get(name, 1.0) * head_loss
            active += 1
        if active == 0:
            # keep the graph alive so callers can still call backward()
            return total + 0.0 * sum(o.sum() for o in outputs.values())
        return total / active

    def _head_loss(self, name: str, logits: Tensor, target: Tensor, attention_mask: Tensor | None) -> Tensor:
        cw = self.class_weights.get(name)
        weight = torch.tensor(cw, device=logits.device, dtype=logits.dtype) if cw else None
        if name in SOFTMAX_HEADS:
            return nn.functional.cross_entropy(logits, target.long(), weight=weight, reduction="none")
        if name in TOKEN_HEADS:
            tok_logits = logits.squeeze(-1)
            tgt = target.to(tok_logits.dtype)
            per_tok = nn.functional.binary_cross_entropy_with_logits(tok_logits, tgt, reduction="none")
            if attention_mask is not None:
                am = attention_mask.to(per_tok.dtype)
                return (per_tok * am).sum(-1) / am.sum(-1).clamp(min=1.0)
            return per_tok.mean(-1)
        tgt = target.to(logits.dtype)
        if logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
            tgt = tgt.reshape(logits.shape)
            return nn.functional.binary_cross_entropy_with_logits(logits, tgt, pos_weight=weight, reduction="none")
        per_el = nn.functional.binary_cross_entropy_with_logits(logits, tgt, pos_weight=weight, reduction="none")
        return per_el.mean(-1)

    # ---------------------------------------------------------------- persist
    def save_pretrained(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(out / ENCODER_SUBDIR)
        torch.save(self.heads.state_dict(), out / HEADS_NAME)
        cfg = {
            "head_sizes": HEAD_SIZES,
            "head_order": list(HEAD_ORDER),
            "head_weights": self.head_weights,
            "class_weights": self.class_weights,
            "dropout": self.dropout_p,
            "hidden_size": self.hidden_size,
            "model_version": self.model_version,
        }
        (out / CONFIG_NAME).write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, device: str = "cpu") -> MultiHeadModel:
        d = Path(model_dir)
        cfg = read_multihead_config(d)
        encoder = AutoModel.from_pretrained(d / ENCODER_SUBDIR)
        model = cls(
            encoder,
            dropout=float(cfg.get("dropout", 0.1)),
            head_weights=cfg.get("head_weights"),
            model_version=str(cfg.get("model_version", "fast-0.1.0")),
            class_weights=cfg.get("class_weights"),
        )
        state = torch.load(d / HEADS_NAME, map_location=device)
        model.heads.load_state_dict(state)
        model.to(device)
        model.eval()
        return model


def read_multihead_config(model_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(model_dir) / CONFIG_NAME).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Tiny offline model for tests and `--smoke` training runs
# --------------------------------------------------------------------------

_TINY_WORDS: tuple[str, ...] = (
    "the", "you", "are", "is", "a", "and", "people", "group", "hate", "love", "[hate]", "[insult]",
)  # fmt: skip


def tiny_config(vocab_size: int = 100) -> PretrainedConfig:
    return AutoConfig.for_model(
        "roberta",
        vocab_size=vocab_size,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=130,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


def make_tiny_tokenizer(vocab_size: int = 100) -> PreTrainedTokenizerFast:
    """Whitespace word-level tokenizer over single letters and a few words; needs no download."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    specials = ["<pad>", "<s>", "</s>", "<unk>"]
    words = [chr(c) for c in range(ord("a"), ord("z") + 1)] + list(_TINY_WORDS)
    vocab: dict[str, int] = {}
    for w in specials + words:
        if w not in vocab and len(vocab) < vocab_size:
            vocab[w] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", pair="<s> $A </s> $B </s>", special_tokens=[("<s>", 1), ("</s>", 2)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        cls_token="<s>",
        sep_token="</s>",
        model_max_length=128,
    )


def make_tiny_model_and_tokenizer(
    vocab_size: int = 100, model_version: str = "fast-tiny"
) -> tuple[MultiHeadModel, PreTrainedTokenizerBase]:
    model = MultiHeadModel.from_config(tiny_config(vocab_size), model_version=model_version)
    model.eval()
    return model, make_tiny_tokenizer(vocab_size)


__all__ = [
    "HEAD_SIZES",
    "HEAD_ORDER",
    "SOFTMAX_HEADS",
    "TOKEN_HEADS",
    "DEFAULT_HEAD_WEIGHTS",
    "MultiHeadModel",
    "read_multihead_config",
    "tiny_config",
    "make_tiny_tokenizer",
    "make_tiny_model_and_tokenizer",
]
