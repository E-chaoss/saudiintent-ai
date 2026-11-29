"""Checks for the grouped split of the simulated Saudi data (Task 4, version 2)."""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "marbert"))
from normalize import normalize_ar   # noqa: E402
from data import load_split          # noqa: E402

SIM = ROOT / "data/simulated"
TRAIN, VAL = SIM / "saudi_sim_train_grouped.csv", SIM / "saudi_sim_val_grouped.csv"
TEST = ROOT / "data/saudi_test/saudi_test_FINAL.csv"


def test_grouped_split_keeps_requests_whole():
    tr, va = pd.read_csv(TRAIN), pd.read_csv(VAL)
    assert len(tr) == 256 and len(va) == 64
    assert not set(tr["base_request_id"]) & set(va["base_request_id"])
    assert (va["intent"].value_counts() == 8).all()
    assert not set(tr["text"].map(normalize_ar)) & set(va["text"].map(normalize_ar))


def test_grouped_split_has_the_same_rows_as_the_original_files():
    orig = pd.concat([pd.read_csv(SIM / "saudi_sim_train.csv"), pd.read_csv(SIM / "saudi_sim_val.csv")])
    new = pd.concat([pd.read_csv(TRAIN), pd.read_csv(VAL)])
    assert set(orig["id"]) == set(new["id"]) and len(orig) == len(new)


def test_simulated_data_does_not_overlap_the_saudi_test_set():
    sim = pd.concat([pd.read_csv(TRAIN), pd.read_csv(VAL)])
    assert not set(sim["text"].map(normalize_ar)) & set(pd.read_csv(TEST)["text"].map(normalize_ar))


def test_config_sim_loads():
    cfg = yaml.safe_load(open(ROOT / "src/marbert/config_sim.yaml", encoding="utf-8"))
    texts, labels = load_split(cfg["paths"]["train"])
    assert len(texts) == len(labels) == 256
