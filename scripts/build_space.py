"""Assemble (and optionally upload) the Hugging Face Space for the fast-tier demo.

Copies ``space/`` (app, requirements, README), the ``hhd`` package, the policy, the
thresholds and the exported model into ``dist/space/``. With ``--repo-id`` it uploads
the folder with ``huggingface_hub`` (needs ``HF_TOKEN`` with write access).

    python scripts/build_space.py --model-dir models/fast-0.1.0
    python scripts/build_space.py --model-dir models/fast-0.1.0 --repo-id <user>/hhd-fast-tier

The model folder must contain ``model.int8.onnx`` plus the tokenizer files and
``multihead_config.json`` written by ``hhd.models.export_onnx`` / ``save_pretrained``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "dist" / "space"
MODEL_FILES_SKIP = {"model.safetensors", "pytorch_model.bin", "model.onnx", "train_summary.json"}


def build(model_dir: Path, out: Path) -> Path:
    if not (model_dir / "model.int8.onnx").exists():
        raise SystemExit(f"{model_dir}/model.int8.onnx not found; run python -m hhd.models.export_onnx first")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("app.py", "requirements.txt", "README.md"):
        shutil.copy2(REPO_ROOT / "space" / name, out / name)
    shutil.copytree(REPO_ROOT / "src" / "hhd", out / "hhd", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(REPO_ROOT / "policy", out / "policy")
    (out / "config").mkdir()
    shutil.copy2(REPO_ROOT / "config" / "thresholds.yaml", out / "config" / "thresholds.yaml")
    model_out = out / "model"
    model_out.mkdir()
    for f in model_dir.iterdir():
        if f.is_file() and f.name not in MODEL_FILES_SKIP:
            shutil.copy2(f, model_out / f.name)
    card = REPO_ROOT / "reports" / "release" / "MODEL_CARD.md"
    if card.exists():
        shutil.copy2(card, out / "MODEL_CARD.md")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"Space folder ready: {out} ({size:.0f} MB)")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--repo-id", help="upload to this Space (e.g. user/hhd-fast-tier)")
    args = ap.parse_args(argv)
    out = build(args.model_dir, args.out)
    if args.repo_id:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.repo_id, repo_type="space")
        print(f"uploaded to https://huggingface.co/spaces/{args.repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
