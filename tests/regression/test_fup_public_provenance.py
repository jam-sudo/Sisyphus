"""Public fup model membership is reproducible from the pinned TDC source."""

import csv
import json

import numpy as np
import pytest

from scripts.retrain_fup_public import (
    DATASET,
    META,
    MODEL,
    ROOT,
    fup_from_percent_bound,
    sha256,
    training_rows,
)
from sisyphus.predict import adme


@pytest.mark.parametrize(("bound", "expected"), [
    ("0.099999999999999999", None),
    ("0.1", 0.999),
    ("0.1001", 0.998999),
    ("99.8999", 0.001001),
    ("99.9", 0.001),
    ("99.900000000000000001", None),
    ("NaN", None),
])
def test_binding_interval_uses_source_percent(bound, expected):
    assert fup_from_percent_bound(bound) == expected


def test_public_fup_training_source_and_artifact_are_pinned():
    rows, human = training_rows()
    with DATASET.open(newline="") as handle:
        fitted = list(csv.DictReader(handle))
    assert human == 1614
    assert len(rows) == 1564
    assert {name for name, _, fup in rows if fup == 0.001} == {
        "CHEMBL604710", "CHEMBL1509029", "CHEMBL205526", "CHEMBL229430",
        "CHEMBL2349312", "CHEMBL247471", "CHEMBL708",
    }
    assert [(r["name"], r["smiles"], float(r["fup"])) for r in fitted] == rows
    metadata = json.loads(META.read_text())
    assert metadata["trained_on"]["dataset_path"] == str(DATASET.relative_to(ROOT))
    assert metadata["trained_on"]["sha256"] == sha256(DATASET)
    assert sha256(DATASET) == "1edacb80ffdd160c10f912325b02eaba618067e09a2b2c35ae1fce257bf719e2"
    assert metadata["trained_on"]["n_drugs_clean"] == len(rows)
    assert metadata["artifact_sha256"] == sha256(MODEL)
    assert sha256(MODEL) == "b2bdd899029f81a7a818a1abdc9107d2c914d658ab8e311b5ee4d02ee3d8a9de"


def test_missing_public_fup_model_does_not_load_legacy_artifact(tmp_path, monkeypatch):
    (tmp_path / "xgboost_fup.json").write_text("legacy model")
    monkeypatch.setattr(adme, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr(adme, "_model_cache", {})
    with pytest.raises(FileNotFoundError, match="xgboost_fup_v2.json"):
        adme._predict_fup(np.zeros((1, 2057)))
