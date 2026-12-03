# Task 6: Prototype development and system testing

| | |
|---|---|
| **Owner** | ___ |
| **Status** | In progress: prototype and system tests ready; default model and hosting pending (ADR 0004) |
| **Inputs** | The best model chosen by Task 5 |
| **Outputs** | Working web prototype, system testing results, live demo |

## What to build
- A simple web page: a box for the customer message, a button, and the predicted intent (with confidence).
- Connect it to the best model. For MARBERTv2: `from marbert.predict import IntentPredictor` (add `src/` to the import path).
- Test it with different messages and handle errors (empty message, model not loaded).
- Proposed hosting for the live demo: Hugging Face Spaces (Gradio), with the model on the Hugging Face Hub. To be confirmed.
- Add a `docs/DEMO.md` with the steps to run the demo for the final presentation.

## How to run

```bash
pip install -r requirements-app.txt          # + requirements-marbert.txt for MARBERTv2
python app/app.py                            # demo on http://127.0.0.1:7860
python app/system_test.py --model marbert    # system tests -> results/app/
```

Full steps for the presentation: [docs/DEMO.md](../docs/DEMO.md).

## Files

| File | What |
|---|---|
| `app.py` | Gradio page: message box, model choice, predicted intent (Arabic + label), confidence, top 3 intents |
| `backends.py` | One wrapper per model (MARBERTv2, GPT-4o mini, TF-IDF + LR) and input checks |
| `system_test_cases.csv` | 20 functional + 8 edge-case messages written for Task 6 (not from the Saudi test set) |
| `system_test.py` | Runs the cases and saves status and response time per message |

## Error handling

Empty or spaces-only message, message over 1000 characters, model folder missing, missing API key,
API failure and unexpected errors all show a message in the page instead of crashing.

The low-confidence hint (below 0.5, `LOW_CONFIDENCE` in `.env`) is display only: the fallback to a human
agent in `src/marbert/README.md` is still proposed.
