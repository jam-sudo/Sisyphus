"""Evaluate measured human IV disposition for dose-normalized oral Cmax."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sisyphus.descriptors import compute_features_v2

HERE = Path(__file__).resolve().parent
E = HERE.parent


def read(path):
    return json.loads(path.read_text())


def proxy(vdss, cl):
    if not all(math.isfinite(x) and x > 0 for x in (vdss, cl)):
        raise ValueError("VDss and CL must be positive and finite")
    rate = 0.12 * cl / vdss
    return math.log10(-math.expm1(-rate) / rate / (70 * vdss))


def fit(x, y):
    model = make_pipeline(StandardScaler(), HuberRegressor(alpha=1, max_iter=500)).fit(x, y)
    assert model[-1].n_iter_ < 500
    return model


def evaluate():
    from scripts.cmax_loss_ablation import paired_scaffold_interval

    pairs = read(E / "cmax_iv_identity568/pairs.json")
    split = read(E / "cmax_pharm_triplet_cmax550/decision.json")
    all_ids = read(E / "cmax_smi_ted127/smiles.json")
    indices = np.array([r["index"] for r in pairs])
    assert len(set(indices)) == 362
    iv = np.array([np.median([proxy(a["v"], a["cl"]) for a in r["rows"]]) for r in pairs])
    np.testing.assert_allclose(iv, [r["log_proxy"] for r in pairs], atol=1e-12, rtol=0)
    for r in pairs:
        assert r["inchikey"] == all_ids["identities"][r["index"]]["inchikey"]
        assert r["name"] == all_ids["names"][r["index"]]
    scaffolds = np.array([all_ids["identities"][i]["scaffold"] for i in indices])
    with np.load(E / "cmax_structure_correction/inputs.npz") as f:
        selected = np.array(split["original_indices"])[indices]
        x, y = f["x"][selected, 2048:], f["y"][selected]
    assert x.shape == (362, 26)
    for j in (0, 100, 361):
        np.testing.assert_allclose(
            compute_features_v2(all_ids["smiles"][indices[j]])[2048:], x[j], rtol=1e-6, atol=1e-6
        )
    names = read(E / "cmax_assay_rebuild153/pool.json")["tasks"]
    cols = [
        names.index("admet2024::" + t)
        for t in (
            "Bioavailability_Ma",
            "HIA_Hou",
            "Caco2_Wang",
            "Pgp_Broccatelli",
            "Lipophilicity_AstraZeneca",
        )
    ]
    with np.load(E / "cmax_eight_thread_evaluation423/features.npz") as f:
        assays = f["real"][indices][:, cols]
    designs = dict(
        measured=np.column_stack((x, iv)),
        structure=x,
        measured_assays=np.column_stack((iv, assays)),
        assays=assays,
    )
    pred = {k: np.full(len(y), np.nan) for k in designs}
    with np.load(E / "cmax_pipeline_crossfit587/oof.npz") as f:
        pred.update(model575=f["provenance"][indices], meta=f["pipeline"][indices])
    folds = np.full(len(y), -1)
    for k, fold in enumerate(split["folds"]):
        tr, te = (np.isin(indices, fold[part]) for part in ("train", "test"))
        assert np.all(tr != te) and not set(scaffolds[tr]) & set(scaffolds[te])
        assert (folds[te] == -1).all()
        folds[te] = k
        for name, features in designs.items():
            pred[name][te] = fit(features[tr], y[tr]).predict(features[te])
    assert (folds >= 0).all() and all(np.isfinite(v).all() for v in pred.values())

    def summary(mask):
        return {k: float(10 ** np.abs(v[mask] - y[mask]).mean()) for k, v in pred.items()}

    result = dict(
        n=len(y),
        aafe=summary(folds >= 0),
        folds=[dict(n=int((folds == k).sum()), aafe=summary(folds == k)) for k in range(5)],
        comparisons={
            k: paired_scaffold_interval(y, v, pred["measured"], scaffolds)
            for k, v in pred.items()
            if k != "measured"
        },
    )
    with (HERE / "iv_predictions.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["name", "fold", "observed_log10_cmax_per_mg", *pred])
        w.writerows(zip((r["name"] for r in pairs), folds, y, *pred.values(), strict=True))
    model = fit(designs["measured"], y)
    weights = model[-1].coef_ / model[0].scale_
    intercept = float(model[-1].intercept_ - weights @ model[0].mean_)
    np.testing.assert_allclose(
        designs["measured"] @ weights + intercept, model.predict(designs["measured"]), atol=1e-11
    )
    (HERE / "iv_model.json").write_text(
        json.dumps(dict(weights=weights.tolist(), intercept=intercept), indent=2)
    )
    (HERE / "iv_result.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("evaluate")
    predict = commands.add_parser("predict")
    predict.add_argument("--smiles", required=True)
    for field in ("dose-mg", "vdss-l-kg", "cl-ml-min-kg"):
        predict.add_argument("--" + field, required=True, type=float)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate()
    else:
        from rdkit import Chem

        if not args.smiles.strip() or Chem.MolFromSmiles(args.smiles) is None:
            parser.error("Invalid SMILES")
        if not math.isfinite(args.dose_mg) or args.dose_mg <= 0:
            parser.error("Dose must be positive and finite")
        model = read(HERE / "iv_model.json")
        values = np.r_[
            compute_features_v2(args.smiles)[2048:], proxy(args.vdss_l_kg, args.cl_ml_min_kg)
        ]
        print(
            json.dumps(
                {
                    "research_parent_cmax_mg_L": args.dose_mg
                    * 10 ** float(values @ model["weights"] + model["intercept"])
                },
                allow_nan=False,
            )
        )
