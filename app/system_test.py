"""Task 6: system test. Runs app/system_test_cases.csv through the same code the demo uses.

    python app/system_test.py --model marbert
    python app/system_test.py --model tfidf

Writes results/app/system_test_<model>.csv and prints a short summary.
These messages are new (not from the Saudi test set); they check that the SYSTEM works
(input checks, errors, response time), not the model's accuracy, which is Task 5's job.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backends import BackendError, MAX_CHARS, ROOT, classify, get_backend  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["marbert", "tfidf"], default="marbert")
    args = ap.parse_args()

    try:
        t0 = time.perf_counter()
        get_backend(args.model)
        load_s = time.perf_counter() - t0
    except BackendError as exc:
        sys.exit(f"Cannot load the model: {exc}")

    cases = pd.read_csv(Path(__file__).with_name("system_test_cases.csv"), dtype=str, keep_default_na=False)
    rows = []
    for case in cases.itertuples():
        text = "وين طلبي " * (MAX_CHARS // 9 + 5) if case.text == "LONG_TEXT" else case.text
        t0 = time.perf_counter()
        try:
            r = classify(text, args.model)
            predicted, confidence, error = r["intent"], r["confidence"], ""
        except BackendError as exc:
            predicted, confidence, error = "", None, str(exc)
        except Exception as exc:          # a crash is a failed test, not a stopped run
            predicted, confidence, error = "", None, f"CRASH {type(exc).__name__}: {exc}"
        ms = (time.perf_counter() - t0) * 1000

        if error.startswith("CRASH"):
            status = "FAIL"
        elif case.expected_intent:
            status = "PASS" if predicted == case.expected_intent else "WRONG_INTENT"
        elif case.case_id in ("E01", "E02", "E03", "E08"):
            status = "PASS" if error else "FAIL"      # these must be rejected with a message
        else:
            status = "PASS"                            # no fixed answer: it only must not crash
        rows.append({"case_id": case.case_id, "type": case.type, "text": case.text,
                     "expected_intent": case.expected_intent, "predicted_intent": predicted,
                     "confidence": confidence, "error_message": error,
                     "time_ms": round(ms, 1), "status": status, "note": case.note})

    out = pd.DataFrame(rows)
    out_dir = ROOT / "results" / "app"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"system_test_{args.model}.csv"
    out.to_csv(out_file, index=False, encoding="utf-8-sig")   # utf-8-sig: Arabic opens correctly in Excel

    print(f"Model load time: {load_s:.1f} s")
    print(out["status"].value_counts().to_string())
    print(f"Median response time: {out['time_ms'].median():.0f} ms")
    print(f"Saved -> {out_file}")


if __name__ == "__main__":
    main()
