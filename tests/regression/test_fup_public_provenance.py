"""Check public fup training boundaries and the shipped model's provenance."""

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


def test_training_rows_recover_only_seven_boundary_measurements():
    rows, human = training_rows()
    with DATASET.open(newline="") as handle:
        shipped = {(r["name"], r["smiles"]): float(r["fup"]) for r in csv.DictReader(handle)}
    corrected = {(name, smiles): fup for name, smiles, fup in rows}
    assert human == 1614
    assert len(corrected) == len(rows) == 1564
    assert len(shipped) == 1557
    for key, fup in shipped.items():
        assert corrected[key] == pytest.approx(fup, rel=0, abs=2e-16)
    assert {(name, fup) for name, smiles, fup in rows if (name, smiles) not in shipped} == {
        ("CHEMBL604710", 0.001), ("CHEMBL1509029", 0.001), ("CHEMBL205526", 0.001),
        ("CHEMBL229430", 0.001), ("CHEMBL2349312", 0.001), ("CHEMBL247471", 0.001),
        ("CHEMBL708", 0.001),
    }


def test_public_fup_training_source_and_artifact_are_pinned():
    metadata = json.loads(META.read_text())
    assert metadata["trained_on"]["dataset_path"] == str(DATASET.relative_to(ROOT))
    assert metadata["trained_on"]["sha256"] == sha256(DATASET)
    assert sha256(DATASET) == "e2c70c83707b2031904a351be76ce61899557a4b14316b9429c4a77fd2eac742"
    assert metadata["trained_on"]["n_drugs_clean"] == 1557
    assert metadata["artifact_sha256"] == sha256(MODEL)
    assert sha256(MODEL) == "b4501d6db2121b20ab1c8815e02637af9b5760646416dc645d6c6e557d41ce3e"


def test_missing_public_fup_model_does_not_load_legacy_artifact(tmp_path, monkeypatch):
    (tmp_path / "xgboost_fup.json").write_text("legacy model")
    monkeypatch.setattr(adme, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr(adme, "_model_cache", {})
    with pytest.raises(FileNotFoundError, match="xgboost_fup_v2.json"):
        adme._predict_fup(np.zeros((1, 2057)))
