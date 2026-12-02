"""Fine-tune the multi-head fast tier with a plain PyTorch loop.

CLI::

    python -m hhd.models.train_multihead --data data/processed/train.parquet \
        --out models/fast-0.1.0 --epochs 3 --lr 2e-5 --batch 32

Input parquet columns: ``text``, ``hate3`` (label or index), ``toxic`` (0/1),
``harass_type`` (list of HARASS_TYPES), ``target`` (list of TARGET_GROUPS),
``severity`` (0..3), ``rationale_spans`` (list of ``[start, end]``). Missing
values mask that head for the row. ``--smoke`` trains a tiny random model on
32 synthetic rows so the CLI can be exercised offline.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from hhd.models.multihead import (
    HEAD_ORDER,
    HEAD_SIZES,
    MultiHeadModel,
    make_tiny_model_and_tokenizer,
)
from hhd.schemas import HARASS_TYPES, HATE3_LABELS, TARGET_GROUPS

_HATE3_INDEX = {lab: i for i, lab in enumerate(HATE3_LABELS)}
_HARASS_INDEX = {lab: i for i, lab in enumerate(HARASS_TYPES)}
_TARGET_INDEX = {lab: i for i, lab in enumerate(TARGET_GROUPS)}


# --------------------------------------------------------------------------- data


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, (list, tuple, np.ndarray)):
        return False
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _as_list(v: Any) -> list[Any]:
    if _is_missing(v):
        return []
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def _hate3_index(v: Any) -> int | None:
    if _is_missing(v):
        return None
    if isinstance(v, str):
        return _HATE3_INDEX.get(v.lower())
    i = int(v)
    return i if 0 <= i < len(HATE3_LABELS) else None


def _multi_hot(values: list[Any], index: dict[str, int], size: int) -> list[float]:
    vec = [0.0] * size
    for v in values:
        if isinstance(v, str) and v in index:
            vec[index[v]] = 1.0
        elif isinstance(v, (int, np.integer)) and 0 <= int(v) < size:
            vec[int(v)] = 1.0
    return vec


class RowDataset(Dataset[dict[str, Any]]):
    def __init__(self, frame: pd.DataFrame) -> None:
        self.rows = frame.to_dict("records")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


class Collator:
    """Tokenises a batch of rows and builds per-head labels and masks."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [str(r.get("text", "")) for r in rows]
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")
        bsz, seq = enc["input_ids"].shape
        labels: dict[str, Tensor] = {
            "hate3": torch.zeros(bsz, dtype=torch.long),
            "toxic": torch.zeros(bsz),
            "harass_type": torch.zeros(bsz, HEAD_SIZES["harass_type"]),
            "target": torch.zeros(bsz, HEAD_SIZES["target"]),
            "severity": torch.zeros(bsz, dtype=torch.long),
            "rationale": torch.zeros(bsz, seq),
        }
        masks: dict[str, Tensor] = {k: torch.zeros(bsz) for k in HEAD_ORDER}
        for i, r in enumerate(rows):
            h = _hate3_index(r.get("hate3"))
            if h is not None:
                labels["hate3"][i] = h
                masks["hate3"][i] = 1.0
            if not _is_missing(r.get("toxic")):
                labels["toxic"][i] = float(r["toxic"])
                masks["toxic"][i] = 1.0
            if not _is_missing(r.get("harass_type")):
                labels["harass_type"][i] = torch.tensor(
                    _multi_hot(_as_list(r["harass_type"]), _HARASS_INDEX, HEAD_SIZES["harass_type"])
                )
                masks["harass_type"][i] = 1.0
            if not _is_missing(r.get("target")):
                labels["target"][i] = torch.tensor(_multi_hot(_as_list(r["target"]), _TARGET_INDEX, HEAD_SIZES["target"]))
                masks["target"][i] = 1.0
            if not _is_missing(r.get("severity")):
                labels["severity"][i] = int(max(0, min(3, int(r["severity"]))))
                masks["severity"][i] = 1.0
            spans = r.get("rationale_spans")
            if not _is_missing(spans):
                char_spans = [(int(p[0]), int(p[1])) for p in (_as_list(x) for x in _as_list(spans)) if len(p) == 2]
                for t, (s, e) in enumerate(offsets[i].tolist()):
                    if e > s and any(a < e and s < b for a, b in char_spans):
                        labels["rationale"][i, t] = 1.0
                masks["rationale"][i] = 1.0
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
            "masks": masks,
        }


# ------------------------------------------------------------------------ smoke data


def synthetic_frame(n: int = 32, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    letters = [chr(c) for c in range(ord("a"), ord("z") + 1)]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        words = [rng.choice(letters) for _ in range(rng.randint(3, 8))]
        hateful = i % 3 == 0
        if hateful:
            words.insert(rng.randrange(len(words)), "[hate]")
        text = " ".join(words)
        row: dict[str, Any] = {"text": text}
        if i % 4 != 3:
            row["hate3"] = "hate" if hateful else "normal"
        if i % 5 != 4:
            row["toxic"] = 1 if hateful else 0
        if i % 2 == 0:
            row["harass_type"] = ["identity_attack"] if hateful else []
            row["target"] = ["other"] if hateful else ["none"]
        if i % 3 != 2:
            row["severity"] = 2 if hateful else 0
        if hateful and "[hate]" in text:
            s = text.index("[hate]")
            row["rationale_spans"] = [[s, s + len("[hate]")]]
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- eval


@torch.no_grad()
def evaluate(model: MultiHeadModel, loader: DataLoader, device: str) -> dict[str, float]:
    """Masked loss plus macro-F1 over labelled ``hate3`` rows."""
    from sklearn.metrics import f1_score

    model.eval()
    losses: list[float] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        am = batch["attention_mask"].to(device)
        out = model(ids, am)
        losses.append(model.compute_loss(out, batch["labels"], batch["masks"], attention_mask=am).item())
        mask = batch["masks"]["hate3"].bool()
        if mask.any():
            y_true.extend(batch["labels"]["hate3"][mask].tolist())
            y_pred.extend(out["hate3"].argmax(-1).cpu()[mask].tolist())
    f1 = float(f1_score(y_true, y_pred, average="macro", labels=list(range(3)), zero_division=0)) if y_true else 0.0
    model.train()
    return {"val_loss": float(np.mean(losses)) if losses else 0.0, "val_hate3_macro_f1": f1}


# -------------------------------------------------------------------------- train


def _linear_warmup(optimizer: AdamW, warmup: int, total: int) -> LambdaLR:
    def fn(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))

    return LambdaLR(optimizer, fn)


def _mlflow(enabled: bool) -> Any:
    if not enabled:
        return None
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


def train(
    model: MultiHeadModel,
    tokenizer: PreTrainedTokenizerBase,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    out_dir: Path,
    *,
    epochs: int = 3,
    lr: float = 2e-5,
    head_lr: float = 1e-4,
    batch_size: int = 32,
    max_length: int = 128,
    warmup_ratio: float = 0.06,
    weight_decay: float = 0.01,
    max_steps: int | None = None,
    eval_every: int = 500,
    device: str = "cpu",
    seed: int = 42,
    use_mlflow: bool = True,
    run_name: str | None = None,
) -> dict[str, float]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    collate = Collator(tokenizer, max_length)
    train_loader = DataLoader(RowDataset(train_df), batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = (
        DataLoader(RowDataset(val_df), batch_size=batch_size, shuffle=False, collate_fn=collate)
        if val_df is not None and len(val_df)
        else None
    )
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * epochs
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    warmup = int(warmup_ratio * total_steps)

    params = [
        {"params": model.encoder.parameters(), "lr": lr},
        {"params": model.heads.parameters(), "lr": head_lr},
    ]
    optimizer = AdamW(params, weight_decay=weight_decay)
    scheduler = _linear_warmup(optimizer, warmup, total_steps)

    mlf = _mlflow(use_mlflow)
    if mlf is not None:
        mlf.set_experiment("fast-tier")
        mlf.start_run(run_name=run_name)
        mlf.log_params(
            {"epochs": epochs, "lr": lr, "head_lr": head_lr, "batch": batch_size, "max_length": max_length,
             "total_steps": total_steps, "seed": seed, "rows": len(train_df)}  # fmt: skip
        )

    model.to(device)
    model.train()
    best_f1 = -1.0
    last_metrics: dict[str, float] = {}
    step = 0
    t0 = time.perf_counter()
    done = False
    for epoch in range(epochs):
        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            out = model(ids, am)
            loss = model.compute_loss(out, batch["labels"], batch["masks"], attention_mask=am)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            if mlf is not None:
                mlf.log_metric("train_loss", loss.item(), step=step)
            if step % 50 == 0 or step == 1:
                print(f"epoch {epoch} step {step}/{total_steps} loss {loss.item():.4f} ({time.perf_counter() - t0:.0f}s)")
            if val_loader is not None and (step % eval_every == 0 or step == total_steps):
                last_metrics = evaluate(model, val_loader, device)
                print(f"  eval step {step}: {last_metrics}")
                if mlf is not None:
                    mlf.log_metrics(last_metrics, step=step)
                if last_metrics["val_hate3_macro_f1"] > best_f1:
                    best_f1 = last_metrics["val_hate3_macro_f1"]
                    model.save_pretrained(out_dir)
                    tokenizer.save_pretrained(out_dir)
            if step >= total_steps:
                done = True
                break
        if done:
            break

    if best_f1 < 0:  # no eval happened: save the final weights
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
    summary = {"steps": float(step), "best_val_hate3_macro_f1": max(best_f1, 0.0), **last_metrics}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if mlf is not None:
        mlf.log_artifacts(str(out_dir))
        mlf.end_run()
    return summary


# ---------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train the multi-head fast tier.")
    ap.add_argument("--data", help="train parquet")
    ap.add_argument("--val", help="validation parquet (default: 10%% split of --data)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="cardiffnlp/twitter-roberta-base-hate-latest", help="encoder checkpoint")
    ap.add_argument("--model-version", default="fast-0.1.0")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny random model on 32 synthetic rows, offline")
    return ap


def main(argv: list[str] | None = None) -> dict[str, float]:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        model, tokenizer = make_tiny_model_and_tokenizer(model_version=f"{args.model_version}-smoke")
        df = synthetic_frame(32, seed=args.seed)
        train_df, val_df = df.iloc[:24], df.iloc[24:]
        max_length = min(args.max_length, 32)
        use_mlflow = False
    else:
        if not args.data:
            raise SystemExit("--data is required unless --smoke is given")
        tokenizer = AutoTokenizer.from_pretrained(args.base)
        model = MultiHeadModel.from_encoder_name(args.base, model_version=args.model_version)
        df = pd.read_parquet(args.data)
        if args.val:
            train_df, val_df = df, pd.read_parquet(args.val)
        else:
            val_df = df.sample(frac=0.1, random_state=args.seed)
            train_df = df.drop(val_df.index)
        max_length = args.max_length
        use_mlflow = not args.no_mlflow

    summary = train(
        model,
        tokenizer,
        train_df,
        val_df,
        out_dir,
        epochs=args.epochs,
        lr=args.lr,
        head_lr=args.head_lr,
        batch_size=args.batch,
        max_length=max_length,
        warmup_ratio=args.warmup_ratio,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        device=args.device if not args.smoke else "cpu",
        seed=args.seed,
        use_mlflow=use_mlflow,
        run_name=f"{args.model_version}__s{args.seed}",
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
