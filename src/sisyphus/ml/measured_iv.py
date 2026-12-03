"""Oral parent Cmax conditional on source-reviewed human IV measurements."""

import json
import math
from statistics import median

import numpy as np
from rdkit import Chem

from sisyphus.core import CmaxPrediction, Distribution, HumanIVMeasurement
from sisyphus.descriptors import compute_features_v2
from sisyphus.ml.registry import verify_model_artifact
from sisyphus.resources import get_resource_config


def measured_iv_features(smiles: str, measurements: tuple[HumanIVMeasurement, ...]) -> np.ndarray:
    """Combine paired IV disposition measurements on their fitted log scale."""
    if not measurements:
        raise ValueError("Provide at least one reviewed human IV measurement")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Measured IV Cmax requires single-component parent SMILES")
    parent_key = Chem.MolToInchiKey(mol)
    proxies = []
    for record in measurements:
        if not isinstance(record, HumanIVMeasurement) or record.parent_inchikey != parent_key:
            raise ValueError("IV measurement must match the full parent InChIKey")
        rate = 0.12 * record.cl_ml_min_kg / record.vdss_l_kg
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("IV measurements exceed the supported numeric range")
        log_fraction = math.log10(-math.expm1(-rate)) - math.log10(rate)
        proxies.append(log_fraction - math.log10(70) - math.log10(record.vdss_l_kg))

    return np.append(compute_features_v2(smiles)[2048:], median(proxies))


def predict_measured_iv(
    smiles: str, dose_mg: float, measurements: tuple[HumanIVMeasurement, ...]
) -> CmaxPrediction:
    """Predict the oral parent Cmax point from reviewed IV disposition."""
    features = measured_iv_features(smiles, measurements)
    path = get_resource_config().model("direct_pk", "measured_iv_cmax.json")
    verify_model_artifact(path)
    model = json.loads(path.read_text())
    log_cmax = float(features @ model["weights"] + model["intercept"]) + math.log10(dose_mg)
    try:
        cmax = 10.0 ** log_cmax
    except OverflowError as exc:
        raise ValueError("Measured IV Cmax exceeds the supported numeric range") from exc
    if not math.isfinite(cmax) or cmax <= 0:
        raise ValueError("Measured IV Cmax exceeds the supported numeric range")
    return CmaxPrediction(Distribution(cmax), "measured_iv", (), ())
