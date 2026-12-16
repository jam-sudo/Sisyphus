"""Regression checks for the measured-IV oral Cmax endpoint."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sisyphus.core import HumanIVMeasurement
from sisyphus.ml.measured_iv import measured_iv_features, predict_measured_iv
from sisyphus.pipeline.predict import predict

ROOT = Path(__file__).resolve().parents[2]
ETHANOL = HumanIVMeasurement(
    "LFQSCWFLJHTTHZ-UHFFFAOYSA-N", 1.0, 5.0, "Synthetic test fixture, row 1", True
)


def test_model_parity_and_replicate_aggregation():
    point = predict_measured_iv("CCO", 10, (ETHANOL,)).cmax.mean
    assert point == pytest.approx(0.13609269252156742, rel=1e-8)
    other = replace(ETHANOL, vdss_l_kg=2, cl_ml_min_kg=50, source="Synthetic fixture, row 2")
    other_point = predict_measured_iv("CCO", 10, (other,)).cmax.mean
    both = predict_measured_iv("OCC", 20, (ETHANOL, other)).cmax.mean
    assert both == pytest.approx(2 * (point * other_point) ** 0.5)


def test_separate_log_medians_preserve_units_and_order():
    high_cl = replace(ETHANOL, vdss_l_kg=2, cl_ml_min_kg=50)
    low_cl = replace(ETHANOL, vdss_l_kg=4, cl_ml_min_kg=1)
    rows = (ETHANOL, high_cl, low_cl)
    features = measured_iv_features("CCO", rows)
    assert features.shape == (28,)
    np.testing.assert_allclose(features[-2:], np.log10([2, 5]))
    np.testing.assert_allclose(measured_iv_features("CCO", rows[:2])[-2:], np.log10([2, 250]) / 2)
    for order in (rows, rows[::-1]):
        point = predict_measured_iv("CCO", 10, order)
        assert point.cmax.mean == pytest.approx(0.0890100044035713, rel=1e-8)
    with pytest.raises(ValueError, match="InChIKey"):
        measured_iv_features(
            "CCO", (*rows, replace(ETHANOL, parent_inchikey="QUSNBJAOOMFDIB-UHFFFAOYSA-N"))
        )


def test_v1_artifacts_are_intact_but_cannot_load_with_v2_features(tmp_path, monkeypatch):
    archive = ROOT / "data/experiments/cmax_paired_iv_review"
    old = (archive / "iv_model.json").read_bytes()
    manifest = (archive / "iv_model.meta.json").read_bytes()
    assert hashlib.sha256(old).hexdigest() == json.loads(manifest)["artifact_sha256"]
    destination = tmp_path / "models/direct_pk"
    destination.mkdir(parents=True)
    (destination / "measured_iv_cmax.json").write_bytes(old)
    (destination / "measured_iv_cmax.meta.json").write_bytes(manifest)
    monkeypatch.setenv("SISYPHUS_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="Feature-schema drift"):
        predict_measured_iv("CCO", 10, (ETHANOL,))


def test_rejects_salt_stereoisomer_and_unsupported_context():
    with pytest.raises(ValueError, match="single-component"):
        predict_measured_iv("CCO.[Cl-]", 10, (ETHANOL,))
    with pytest.raises(ValueError, match="InChIKey"):
        predict_measured_iv(
            "C[C@@H](O)C(=O)O",
            10,
            (replace(ETHANOL, parent_inchikey="JVTAAEKCZFNVCJ-REOHCLBHSA-N"),),
        )
    for kwargs in ({"route": "iv"}, {"phenotypes": {"CYP2D6": "PM"}}):
        with pytest.raises(ValueError, match="default physiology"):
            predict("CCO", 10, measured_iv=(ETHANOL,), **kwargs)
    with pytest.raises(ValueError, match="at least one"):
        predict("CCO", 10, measured_iv=())
