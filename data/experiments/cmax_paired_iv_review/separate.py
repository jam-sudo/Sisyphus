"""Replay the paired IV comparison and optionally verify the fitted coefficients."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[2] / "models/direct_pk/measured_iv_cmax.json"
SEED = 2026121401
DRAWS = 100_000


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed input: {path.name}")
    return data.decode()


def metrics(delta, folds):
    error = np.abs(delta)
    return {
        "aafe": 10 ** error.mean(),
        "within_two": int((error <= np.log10(2)).sum()),
        "over_ten": int((error > 1).sum()),
        "p90": np.quantile(10**error, 0.9),
        "geometric_predicted_over_observed": 10 ** delta.mean(),
        "fold_aafe": [10 ** error[folds == i].mean() for i in range(5)],
    }


def interval(change, groups):
    counts = np.bincount(groups)
    totals = np.bincount(groups, weights=change)
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(DRAWS // 1000):
        idx = rng.integers(len(counts), size=(1000, len(counts)))
        means.append(totals[idx].sum(axis=1) / counts[idx].sum(axis=1))
    return np.quantile(10 ** np.concatenate(means), [0.025, 0.975]).tolist()


def refit(source, names, y, folds, groups, expected):
    from measured_iv import fit
    from threadpoolctl import threadpool_limits

    from sisyphus.core import HumanIVMeasurement
    from sisyphus.ml.measured_iv import measured_iv_features

    pairs = json.loads(
        checked(HERE.parent / "cmax_iv_identity568/pairs.json", source["paired_iv_records_sha256"])
    )
    structures = json.loads(
        checked(HERE.parent / "cmax_smi_ted127/smiles.json", source["structure_inventory_sha256"])
    )
    design, scaffolds = [], []
    for name, pair in zip(names, pairs, strict=True):
        i = pair["index"]
        identity = structures["identities"][i]
        if name != pair["name"] or name != structures["names"][i]:
            raise ValueError("IV parent order changed")
        if pair["inchikey"] != identity["inchikey"]:
            raise ValueError("IV structure changed")
        records = tuple(
            HumanIVMeasurement(pair["inchikey"], r["v"], r["cl"], r["reference"], True)
            for r in pair["rows"]
        )
        design.append(measured_iv_features(structures["smiles"][i], records))
        scaffolds.append(identity["scaffold"])
    np.testing.assert_array_equal(np.unique(scaffolds, return_inverse=True)[1], groups)
    x = np.stack(design)
    with threadpool_limits(1):
        for i in range(5):
            test = folds == i
            pred = fit(x[~test], y[~test]).predict(x[test])
            np.testing.assert_allclose(pred, expected[test], rtol=0, atol=1e-9)
        fitted = fit(x, y)
    weights = fitted[-1].coef_ / fitted[0].scale_
    intercept = fitted[-1].intercept_ - fitted[0].mean_ @ weights
    model = json.loads(MODEL.read_text())
    np.testing.assert_allclose(weights, model["weights"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(intercept, model["intercept"], rtol=0, atol=1e-9)


def replay(verify_fit=False):
    manifest = json.loads(MODEL.with_suffix(".meta.json").read_text())
    checked(MODEL, manifest["artifact_sha256"])
    source = manifest["trained_on"]
    old = checked(HERE / "iv_predictions.csv", source["sha256"])
    new = checked(HERE / "separate_predictions.csv", source["predictions_sha256"])
    data = list(csv.DictReader(old.splitlines()))
    separate = list(csv.DictReader(new.splitlines()))
    names = [r["name"] for r in data]
    if names != [r["name"] for r in separate] or len(names) != 362 or len(set(names)) != 362:
        raise ValueError("Expected one prediction per parent in the original order")
    folds = np.array([int(r["fold"]) for r in data])
    groups = np.array([int(r["scaffold"]) for r in separate])
    np.testing.assert_array_equal(np.unique(folds), np.arange(5))
    np.testing.assert_array_equal(np.unique(groups), np.arange(267))
    if len(set(zip(folds, groups, strict=True))) != 267:
        raise ValueError("A scaffold crosses validation folds")
    y = np.array([float(r[source["target_column"]]) for r in data])
    proxy = np.array([float(r["measured"]) for r in data])
    pred = np.array([float(r["predicted_log10_cmax_per_mg"]) for r in separate])
    if verify_fit:
        refit(source, names, y, folds, groups, pred)
    change = abs(pred - y) - abs(proxy - y)
    return {
        "evaluation": "Retrospective development, five scaffold folds",
        "n_compounds": len(y),
        "n_scaffolds": len(np.unique(groups)),
        "proxy": metrics(proxy - y, folds),
        "separate": metrics(pred - y, folds),
        "paired": {
            "aafe_ratio": 10 ** change.mean(),
            "scaffold_ci95": interval(change, groups),
            "draws": DRAWS,
            "seed": SEED,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Requires the original IV archives")
    print(json.dumps(replay(parser.parse_args().refit), indent=2, allow_nan=False))
