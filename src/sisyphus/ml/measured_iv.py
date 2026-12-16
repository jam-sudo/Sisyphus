"""Oral parent Cmax conditional on source-reviewed human IV measurements."""

import json
import math

import numpy as np
from rdkit import Chem

from sisyphus.core import CmaxPrediction, Distribution, HumanIVMeasurement
from sisyphus.descriptors import compute_features_v2
from sisyphus.ml.registry import verify_model_artifact
from sisyphus.resources import get_resource_config


def measured_iv_features(smiles: str, measurements: tuple[HumanIVMeasurement, ...]) -> np.ndarray:
    """Append separate median log10 VDss and CL values to the parent descriptors."""
    if not measurements:
        raise ValueError("Provide at least one reviewed human IV measurement")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Measured IV Cmax requires single-component parent SMILES")
    parent_key = Chem.MolToInchiKey(mol)
    pairs = []
    for record in measurements:
        if not isinstance(record, HumanIVMeasurement) or record.parent_inchikey != parent_key:
            raise ValueError("IV measurement must match the full parent InChIKey")
        pairs.append((record.vdss_l_kg, record.cl_ml_min_kg))

    disposition = np.median(np.log10(np.asarray(pairs, dtype=float)), axis=0)
    return np.concatenate((compute_features_v2(smiles)[2048:], disposition))


def predict_measured_iv(
    smiles: str, dose_mg: float, measurements: tuple[HumanIVMeasurement, ...]
) -> CmaxPrediction:
    """Predict the oral parent Cmax point from reviewed IV disposition."""
    features = measured_iv_features(smiles, measurements)
    path = get_resource_config().model("direct_pk", "measured_iv_cmax.json")
    schema = verify_model_artifact(path)["feature_schema"]
    model = json.loads(path.read_text())
    weights = np.asarray(model["weights"], dtype=float)
    if (
        schema["name"] != "measured_iv_features"
        or schema["n_features"] != features.size
        or weights.shape != features.shape
    ):
        raise ValueError("Measured IV model and feature schema disagree")
    log_cmax = float(features @ weights + model["intercept"]) + math.log10(dose_mg)
    try:
        cmax = 10.0 ** log_cmax
    except OverflowError as exc:
        raise ValueError("Measured IV Cmax exceeds the supported numeric range") from exc
    if not math.isfinite(cmax) or cmax <= 0:
        raise ValueError("Measured IV Cmax exceeds the supported numeric range")
    return CmaxPrediction(Distribution(cmax), "measured_iv", (), ())
