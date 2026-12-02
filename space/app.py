"""Public demo of the fast tier on a free Hugging Face CPU Space.

Shows the decision band and the words that drove it, never raw probabilities
(docs/11-ethics-privacy-compliance.md, public-facing elements). The model is the
ONNX INT8 export in ``model/``; thresholds come from ``config/thresholds.yaml``.
Nothing typed into the demo is stored.
"""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HHD_HOME", str(HERE))
os.environ.setdefault("HHD_FAST_ONNX_PATH", str(HERE / "model" / "model.int8.onnx"))
os.environ.setdefault("HHD_THRESHOLDS_PATH", str(HERE / "config" / "thresholds.yaml"))

import gradio as gr  # noqa: E402

from hhd.config import get_settings  # noqa: E402
from hhd.models.fast_tier import MultiHeadScorer  # noqa: E402
from hhd.normalise.text import normalise_text  # noqa: E402
from hhd.router import Router  # noqa: E402

BAND_TEXT = {
    "pass": "No action. The fast tier sees no policy problem.",
    "escalate": "Uncertain. In the full system this post goes to the policy reasoner and a human reviewer.",
    "auto_label": "Likely violation. In the full system this post gets a warning label that viewers can switch off.",
}
TARGET_TEXT = {
    "none": "no protected group",
    "race_ethnicity": "race or ethnicity",
    "religion": "religion",
    "gender": "gender",
    "sexual_orientation": "sexual orientation",
    "disability": "disability",
    "nationality": "nationality",
    "other": "another group",
}

settings = get_settings()
scorer = MultiHeadScorer(onnx_path=settings.fast_onnx_path, max_length=settings.fast_max_length)
router = Router(settings)


def moderate(text: str) -> tuple[str, list[tuple[str, str | None]]]:
    text = (text or "").strip()[:1000]
    if not text:
        return "Type a post to check.", []
    norm = normalise_text(text)
    [record] = scorer.score_texts([norm])
    decision = router.route(record)
    target = TARGET_TEXT.get(record.top_target, record.top_target) if decision.band != "pass" else None
    summary = f"**{decision.band.replace('_', ' ').title()}.** {BAND_TEXT[decision.band]}"
    if target and target != "no protected group":
        summary += f"\n\nLikely target: {target}."
    pieces: list[tuple[str, str | None]] = []
    cursor = 0
    for span in sorted(record.rationale, key=lambda s: s.start) if decision.band != "pass" else []:
        if span.start > cursor:
            pieces.append((norm[cursor : span.start], None))
        pieces.append((norm[span.start : span.end], "influential"))
        cursor = max(cursor, span.end)
    pieces.append((norm[cursor:], None))
    return summary, pieces


demo = gr.Interface(
    fn=moderate,
    inputs=gr.Textbox(lines=4, label="Post", placeholder="Paste a public post to see how the fast tier would route it"),
    outputs=[gr.Markdown(label="Decision"), gr.HighlightedText(label="Words that drove the decision")],
    title="Hate speech and harassment fast tier",
    description=(
        "Research demo. Automated and experimental: it makes mistakes, especially on reclaimed slurs, "
        "counter speech and dialect. Decisions here have no effect anywhere. Text is not stored."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
