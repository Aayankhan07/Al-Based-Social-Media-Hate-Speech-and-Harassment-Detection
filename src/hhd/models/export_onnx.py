"""Export a ``MultiHeadModel`` checkpoint to ONNX (opset 17, dynamic axes) and INT8.

CLI::

    python -m hhd.models.export_onnx --model-dir models/fast-0.1.0 --out models/fast-0.1.0/model.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import Tensor, nn

from hhd.models.multihead import HEAD_ORDER, MultiHeadModel

OPSET = 17


class _TupleWrapper(nn.Module):
    """ONNX wants positional outputs; emit the heads in ``HEAD_ORDER``."""

    def __init__(self, model: MultiHeadModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> tuple[Tensor, ...]:
        out = self.model(input_ids, attention_mask)
        return tuple(out[name] for name in HEAD_ORDER)


def export_model(
    model_dir: str | Path,
    out_path: str | Path,
    *,
    quantize: bool = True,
    seq_len: int = 16,
) -> tuple[Path, Path | None]:
    """Write ``out_path`` (fp32) and, if ``quantize``, ``<stem>.int8.onnx``. Returns both paths."""
    model_dir = Path(model_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = MultiHeadModel.from_pretrained(model_dir)
    model.eval()
    wrapper = _TupleWrapper(model).eval()
    vocab = int(model.encoder.config.vocab_size)
    input_ids = torch.randint(3, max(vocab, 4), (2, seq_len), dtype=torch.int64)
    attention_mask = torch.ones((2, seq_len), dtype=torch.int64)
    dynamic: dict[int, str] = {0: "batch", 1: "seq"}
    dynamic_axes: dict[str, dict[int, str]] = {"input_ids": dynamic, "attention_mask": dynamic}
    for name in HEAD_ORDER:
        dynamic_axes[name] = {0: "batch", 1: "seq"} if name == "rationale" else {0: "batch"}

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask),
            str(out_path),
            input_names=["input_ids", "attention_mask"],
            output_names=list(HEAD_ORDER),
            dynamic_axes=dynamic_axes,
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )

    int8_path: Path | None = None
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = out_path.with_name(out_path.stem + ".int8.onnx")
        quantize_dynamic(str(out_path), str(int8_path), weight_type=QuantType.QInt8)
    return out_path, int8_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export MultiHeadModel to ONNX and INT8.")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default=None, help="fp32 ONNX path (default <model-dir>/model.onnx)")
    ap.add_argument("--no-quantize", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else Path(args.model_dir) / "model.onnx"
    fp32, int8 = export_model(args.model_dir, out, quantize=not args.no_quantize)
    print(f"wrote {fp32}")
    if int8:
        print(f"wrote {int8}")


if __name__ == "__main__":
    main()
