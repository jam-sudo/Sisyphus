"""Validate model manifests and fail closed on artifact or feature drift."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


REQUIRED_TOP_LEVEL = (
    "version",
    "artifact_sha256",
    "target",
    "trained_on",
    "feature_schema",
    "trained_at",
    "n_drugs_original",
    "n_drugs_excluded",
    "holdout_version",
    "holdout_metric",
    "hyperparameters",
    "retrained_reason",
)

REQUIRED_FEATURE_SCHEMA = ("name", "n_features", "sha256", "description")

# Canonical SMILES used to compute the feature-vector fingerprint.
# See docs/science/model_manifest_schema.md.
CANONICAL_SMILES = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"  # caffeine


# ---------------------------------------------------------------------------
# Manifest path resolution
# ---------------------------------------------------------------------------


def manifest_path_for(model_path: Path) -> Path:
    """Return the canonical manifest path next to a model artifact.

    Two conventions are supported:

    - ``models/adme/xgboost_fup_v2.json``    → ``models/adme/xgboost_fup_v2.meta.json``
    - ``models/direct_pk/xgboost_cmax.json`` → ``models/direct_pk/xgboost_cmax.meta.json``
    """
    return model_path.with_suffix(".meta.json")


# ---------------------------------------------------------------------------
# Manifest load / validate
# ---------------------------------------------------------------------------


def load_manifest(model_path: Path) -> dict[str, Any] | None:
    """Load the manifest accompanying a model artifact, or None.

    Emits a logger warning if the manifest file is missing.  Does not
    validate schema — see :func:`validate_manifest`.
    """
    mpath = manifest_path_for(model_path)
    if not mpath.exists():
        logger.warning("model manifest missing: %s", mpath)
        return None
    try:
        with open(mpath) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("model manifest unreadable (%s): %s", mpath, e)
        return None


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    """Validate a manifest against the schema.

    Returns a list of warning strings (empty list = clean).  Does not
    raise — caller decides whether warnings are fatal.
    """
    warnings: list[str] = []
    for field_name in REQUIRED_TOP_LEVEL:
        if field_name not in manifest:
            warnings.append(f"manifest field missing: {field_name}")

    feat = manifest.get("feature_schema")
    if isinstance(feat, dict):
        for key in REQUIRED_FEATURE_SCHEMA:
            if key not in feat:
                warnings.append(f"feature_schema field missing: {key}")
    else:
        warnings.append("feature_schema must be an object")

    return warnings


# ---------------------------------------------------------------------------
# Feature hash
# ---------------------------------------------------------------------------


def compute_feature_hash_v1() -> str:
    """Compute sha256 of compute_features(caffeine) under the v1 pipeline.

    Uses the 2048-Morgan + 9-descriptor pipeline shared by the majority
    of the pipeline's XGBoost models.
    """
    from sisyphus.descriptors import compute_features

    feats = compute_features(CANONICAL_SMILES)
    return hashlib.sha256(feats.tobytes()).hexdigest()


def compute_feature_hash_v2() -> str:
    """Compute sha256 of compute_features_v2(caffeine) under the v2 pipeline.

    The v1 pipeline plus the 17-element pH-7.4 ionization block.
    """
    from sisyphus.descriptors import compute_features_v2

    feats = compute_features_v2(CANONICAL_SMILES)
    return hashlib.sha256(feats.tobytes()).hexdigest()


def feature_schema_v2() -> dict[str, Any]:
    """Return the manifest ``feature_schema`` block for a v2-trained model."""
    from sisyphus.descriptors import N_IONIZATION_FEATURES

    return {
        "name": "compute_features_v2",
        "n_features": 2057 + N_IONIZATION_FEATURES,
        "sha256": compute_feature_hash_v2(),
        "description": (
            "Morgan fingerprint (2048 bits, radius=2) + 9 normalized RDKit "
            "descriptors (LogP, TPSA, MW, HAcceptors, HDonors, RotBonds, "
            "RingCount, FractionCSP3, MolMR) + 17-element pH-7.4 ionization "
            "block (strong-acid/strong-base group counts with aryl amines "
            "counted separately from aliphatic amines, net-charge class "
            "one-hot, formal charge). The first 2057 elements are "
            "bit-identical to compute_features_v1. See "
            "src/sisyphus/descriptors.py::compute_features_v2."
        ),
    }


def compute_feature_hash_measured_iv() -> str:
    """Fingerprint the fitted 27 inputs on caffeine with VDss 1 and CL 5."""
    from sisyphus.core import HumanIVMeasurement
    from sisyphus.ml.measured_iv import measured_iv_features

    record = HumanIVMeasurement("RYYVLZVUVIJVGH-UHFFFAOYSA-N", 1.0, 5.0, "schema fixture", True)
    features = measured_iv_features(CANONICAL_SMILES, (record,))
    return hashlib.sha256(features.round(12).astype("<f8").tobytes()).hexdigest()


def compute_feature_hash_logp_corr_6() -> str:
    """Fingerprint the six Crippen-correction inputs on canonical caffeine."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(CANONICAL_SMILES)
    feats = np.array([[
        Descriptors.MolLogP(mol),
        Descriptors.MolWt(mol),
        Descriptors.TPSA(mol),
        float(Descriptors.NumHDonors(mol)),
        float(Descriptors.NumHAcceptors(mol)),
        float(Descriptors.NumRotatableBonds(mol)),
    ]])
    return hashlib.sha256(feats.tobytes()).hexdigest()


def check_feature_hash(manifest: dict[str, Any], expected_sha256: str) -> str | None:
    """Return a warning string if the manifest's feature hash disagrees.

    ``expected_sha256`` is the hash recomputed from the current code
    path.  A mismatch means the feature pipeline has drifted since the
    model was trained and its predictions may be meaningless.  Returns
    ``None`` on match.
    """
    feat = manifest.get("feature_schema", {})
    recorded = feat.get("sha256") if isinstance(feat, dict) else None
    if recorded is None:
        return "feature_schema.sha256 not recorded"
    if recorded != expected_sha256:
        return (
            f"feature schema hash mismatch: expected {expected_sha256}, "
            f"got {recorded}"
        )
    return None


@functools.lru_cache(maxsize=1)
def _current_feature_hash_v1() -> str:
    """Current-pipeline feature hash, cached (one caffeine featurization/process)."""
    return compute_feature_hash_v1()


@functools.lru_cache(maxsize=1)
def _current_feature_hash_v2() -> str:
    """Current v2-pipeline feature hash, cached."""
    return compute_feature_hash_v2()


def verify_model_artifact(model_json_path: Path | str) -> dict[str, Any]:
    """Check artifact integrity and, where defined, feature-schema drift."""

    path = Path(model_json_path)
    manifest = load_manifest(path)
    if manifest is None:
        raise ValueError(f"Model manifest unavailable for {path}")
    problems = validate_manifest(manifest)
    if problems:
        raise ValueError(f"Model manifest incomplete for {path}: {'; '.join(problems)}")
    actual_artifact_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if manifest["artifact_sha256"] != actual_artifact_sha:
        raise ValueError(
            f"Model artifact hash mismatch for {path}: "
            f"manifest={manifest['artifact_sha256']}, actual={actual_artifact_sha}"
        )
    feature_schema = manifest.get("feature_schema", {})
    name = feature_schema.get("name")
    if name == "artifact_only":
        if feature_schema.get("sha256") != "not_applicable":
            raise ValueError(f"Invalid artifact-only schema for {path}")
        return manifest
    if name == "compute_features_v1":
        expected = _current_feature_hash_v1()
    elif name == "compute_features_v2":
        expected = _current_feature_hash_v2()
    elif name == "measured_iv_features":
        expected = compute_feature_hash_measured_iv()
    elif name == "logp_corr_6":
        expected = compute_feature_hash_logp_corr_6()
    else:
        raise ValueError(f"Unknown feature schema for {path}: {name}")
    warning = check_feature_hash(manifest, expected)
    if warning:
        raise ValueError(f"Feature-schema drift for {path}: {warning}")
    return manifest
