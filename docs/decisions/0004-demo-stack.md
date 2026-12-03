# ADR 0004: Web demo stack (Task 6)

Status: **Proposed** by the Task 6 owner, team decision pending.

## Decision (proposed)

- Build the demo with **Gradio** (new library, `requirements-app.txt`), as suggested in `app/README.md`.
- The demo can run any of the three models through `app/backends.py`; the default is set by `DEMO_MODEL`.
- Every backend uses `normalize_ar()` and `src/labels.py`, like the models in Tasks 3–5.

## Open: which model the demo shows by default

Task 5 (`results/evaluation/evaluation_report.md`, provisional) found GPT-4o mini best (97.47% macro F1)
and MARBERTv2 the best locally trained model (93.32%). Options:

1. **MARBERTv2** (`marbert-sim-best`): runs offline, no API cost, shows confidence scores.
2. **GPT-4o mini**: highest accuracy, but needs internet and an API key during the live demo, and gives no confidence.

## Hosting (open)

Local laptop for the presentation, or Hugging Face Spaces with the model on the Hugging Face Hub.
