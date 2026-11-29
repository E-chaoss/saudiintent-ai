"""Re-split the simulated Saudi data by base request (proposed fix, Task 4).

The current files in data/simulated/ were split row by row, so the four styles of one request can
land on both sides (train and validation). The model then validates on near-copies of what it
trained on, and the validation score is too high. This script keeps every request whole:
all four styles of a request go to train, or all four go to validation.

It reads the two existing files (it does not change them) and writes two new ones:
    data/simulated/saudi_sim_train_grouped.csv
    data/simulated/saudi_sim_val_grouped.csv

Run from the repo root:
    python src/marbert/split_simulated.py
The result is the same every time (fixed seed), so every model can use the same split.
"""
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from normalize import normalize_ar   # noqa: E402
from labels import INTENTS           # noqa: E402

SRC = [ROOT / "data/simulated/saudi_sim_train.csv", ROOT / "data/simulated/saudi_sim_val.csv"]
OUT_TRAIN = ROOT / "data/simulated/saudi_sim_train_grouped.csv"
OUT_VAL = ROOT / "data/simulated/saudi_sim_val_grouped.csv"
VAL_REQUESTS_PER_INTENT = 2      # 2 requests x 4 styles x 8 intents = 64 validation rows
SEED = 42


def main():
    df = pd.concat([pd.read_csv(p) for p in SRC], ignore_index=True)
    df = df.sort_values("id").reset_index(drop=True)
    if df["id"].duplicated().any():
        sys.exit("Some ids appear in both source files; stopping.")

    rng = random.Random(SEED)
    val_requests = set()
    for intent in INTENTS:
        requests = sorted(df.loc[df["intent"] == intent, "base_request_id"].unique())
        val_requests.update(rng.sample(requests, VAL_REQUESTS_PER_INTENT))

    is_val = df["base_request_id"].isin(val_requests)
    train, val = df[~is_val], df[is_val]

    # Safety checks: no request on both sides, no identical text on both sides.
    assert not set(train["base_request_id"]) & set(val["base_request_id"])
    same_text = set(train["text"].map(normalize_ar)) & set(val["text"].map(normalize_ar))
    assert not same_text, f"identical texts across the split: {sorted(same_text)[:3]}"

    train.to_csv(OUT_TRAIN, index=False, encoding="utf-8")
    val.to_csv(OUT_VAL, index=False, encoding="utf-8")
    print(f"train: {len(train)} rows, {train['base_request_id'].nunique()} requests -> {OUT_TRAIN.relative_to(ROOT)}")
    print(f"val:   {len(val)} rows, {val['base_request_id'].nunique()} requests -> {OUT_VAL.relative_to(ROOT)}")
    print("validation requests:", ", ".join(sorted(val_requests)))


if __name__ == "__main__":
    main()
