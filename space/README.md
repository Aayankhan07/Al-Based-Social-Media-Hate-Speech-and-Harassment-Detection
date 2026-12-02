---
title: Hate Speech and Harassment Fast Tier
emoji: 🛡️
colorFrom: gray
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-4.0
---

# Hate speech and harassment fast tier (research demo)

This Space runs the fast tier of an explainable, human-in-the-loop moderation system: a multi-head RoBERTa encoder exported to ONNX INT8, served on the free CPU tier. It shows the decision band (pass, escalate or auto-label) and highlights the words that drove the decision. It never shows raw probabilities.

The demo is automated and experimental. It is known to make mistakes on reclaimed slurs, counter speech and dialect. Nothing typed here is stored, and decisions here have no effect on any platform.

- Base model: `cardiffnlp/twitter-roberta-base-hate-latest` (CC-BY-4.0), fine-tuned with six heads.
- Model card, gate results and dataset licences: see `MODEL_CARD.md` in this Space.
- Policy: `policy/policy.md`.

Built by `scripts/build_space.py` from the project repository.
