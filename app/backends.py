"""Task 6: one small wrapper per model, so the demo and the system tests use the same code.

Every backend returns the same dict:
    {"intent": "track_order", "confidence": 0.97 or None, "scores": {...} or None}

Which models are available depends on what is on your machine:
- "marbert": the fine-tuned MARBERTv2 folder (from Google Drive) in models/marbert/best/
             or the path in MARBERT_MODEL_PATH (.env). Needs requirements-marbert.txt.
- "tfidf":   models/tfidf_lr/model.joblib, made by `python src/baselines/tfidf_lr.py --mode train`.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labels import INTENTS          # noqa: E402  fixed label order shared by every model
from normalize import normalize_ar  # noqa: E402  the same normalization as in training

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:   # python-dotenv is optional; environment variables still work
    pass

MAX_CHARS = 1000


class BackendError(Exception):
    """A problem the user should see as a clear message (model missing, key missing...)."""


class MarbertBackend:
    name = "MARBERTv2"

    def __init__(self):
        path = Path(os.getenv("MARBERT_MODEL_PATH") or ROOT / "models" / "marbert" / "best")
        if not path.is_absolute():
            path = ROOT / path
        if not (path / "config.json").exists():
            raise BackendError(
                f"MARBERTv2 model not found in {path}. Download 'marbert-sim-best' from the team "
                "Google Drive into models/marbert/best/ (or set MARBERT_MODEL_PATH in .env).")
        try:
            from marbert.predict import IntentPredictor
        except ImportError as exc:
            raise BackendError("PyTorch/Transformers missing: pip install -r requirements-marbert.txt") from exc
        self.predictor = IntentPredictor(path)

    def predict(self, text):
        return self.predictor.predict(text)


class TfidfBackend:
    name = "TF-IDF + LR"

    def __init__(self):
        path = ROOT / "models" / "tfidf_lr" / "model.joblib"
        if not path.exists():
            raise BackendError("TF-IDF model not found. Run: python src/baselines/tfidf_lr.py --mode train")
        import joblib
        self.pipeline = joblib.load(path)

    def predict(self, text):
        probs = self.pipeline.predict_proba([normalize_ar(text)])[0]
        scores = {label: round(float(p), 4) for label, p in zip(self.pipeline.classes_, probs)}
        scores = {label: scores.get(label, 0.0) for label in INTENTS}
        best = max(scores, key=scores.get)
        return {"intent": best, "confidence": scores[best], "scores": scores}


BACKENDS = {"marbert": MarbertBackend, "tfidf": TfidfBackend}
_loaded = {}


def get_backend(key):
    """Load a backend once and keep it in memory (the model is big; loading it per message is slow)."""
    if key not in BACKENDS:
        raise BackendError(f"Unknown model '{key}'. Choose one of: {', '.join(BACKENDS)}")
    if key not in _loaded:
        _loaded[key] = BACKENDS[key]()
    return _loaded[key]


def pick_backend():
    """Use the first model that loads: DEMO_MODEL from .env first, then marbert, tfidf.
    Returns (key, notes) where notes explain why the models before it were skipped."""
    preferred = os.getenv("DEMO_MODEL", "marbert")
    order = [preferred] + [k for k in BACKENDS if k != preferred]
    notes = []
    for key in order:
        try:
            get_backend(key)
            return key, notes
        except BackendError as exc:
            notes.append(f"{key}: {exc}")
        except Exception as exc:
            notes.append(f"{key}: {type(exc).__name__}: {exc}")
    raise BackendError("No model could be loaded:\n" + "\n".join(notes))


def classify(message, key):
    """Check the input, then run the chosen model. Raises BackendError with a readable message."""
    if message is None or not normalize_ar(message):
        raise BackendError("Please type a customer message first.")
    if len(message) > MAX_CHARS:
        raise BackendError(f"The message is too long ({len(message)} characters, max {MAX_CHARS}).")
    result = get_backend(key).predict(message)
    if result["intent"] not in INTENTS:
        raise BackendError(f"The model returned an unknown intent: {result['intent']}")
    return result
