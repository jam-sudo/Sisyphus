"""Regression checks for the measured-IV oral Cmax endpoint."""

from dataclasses import replace

import pytest

from sisyphus.core import HumanIVMeasurement
from sisyphus.ml.measured_iv import predict_measured_iv
from sisyphus.pipeline.predict import predict

ETHANOL = HumanIVMeasurement(
    "LFQSCWFLJHTTHZ-UHFFFAOYSA-N", 1.0, 5.0, "Synthetic test fixture, row 1", True
)


def test_model_parity_and_replicate_aggregation():
    point = predict_measured_iv("CCO", 10, (ETHANOL,)).cmax.mean
    assert point == pytest.approx(0.15881503392352878, rel=1e-8)
    other = replace(ETHANOL, vdss_l_kg=2, cl_ml_min_kg=50, source="Synthetic fixture, row 2")
    other_point = predict_measured_iv("CCO", 10, (other,)).cmax.mean
    both = predict_measured_iv("OCC", 20, (ETHANOL, other)).cmax.mean
    assert both == pytest.approx(2 * (point * other_point) ** 0.5)


def test_rejects_salt_stereoisomer_and_unsupported_context():
    with pytest.raises(ValueError, match="single-component"):
        predict_measured_iv("CCO.[Cl-]", 10, (ETHANOL,))
    with pytest.raises(ValueError, match="InChIKey"):
        predict_measured_iv(
            "C[C@@H](O)C(=O)O", 10,
            (replace(ETHANOL, parent_inchikey="JVTAAEKCZFNVCJ-REOHCLBHSA-N"),),
        )
    for kwargs in ({"route": "iv"}, {"phenotypes": {"CYP2D6": "PM"}}):
        with pytest.raises(ValueError, match="default physiology"):
            predict("CCO", 10, measured_iv=(ETHANOL,), **kwargs)
    with pytest.raises(ValueError, match="at least one"):
        predict("CCO", 10, measured_iv=())
