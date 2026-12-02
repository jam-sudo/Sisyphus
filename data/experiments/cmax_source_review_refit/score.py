"""Compare both forecasts against identical adjudicated observations."""

import csv
import json
from pathlib import Path
import numpy as np
from scripts.cmax_loss_ablation import paired_scaffold_interval

P = Path(__file__).resolve().parent
E = P.parent


def read(p):
    return json.loads(p.read_text())


ids = E / "cmax_smi_ted127/smiles.json"
data = list(csv.DictReader((E / "cmax_structure_correction/cmax_candidate.csv").open()))
names = read(ids)["names"]
assert names == [r["name"] for r in data]
changes = read(P / "changes.json")
y = np.array([float(r["log_cmax_per_dose"]) for r in data])
unchanged = np.array([n not in changes for n in names])
for i, n in enumerate(names):
    if n in changes:
        r = changes[n]
        y[i] = np.log10(r["cmax_ng_ml"] / 1000 / r["dose_mg"])
pred = np.full(len(y), np.nan)
for k, fold in enumerate(read(E / "cmax_pharm_triplet_cmax550/decision.json")["folds"]):
    with np.load(P / f"fold_{k}.npz") as f:
        np.testing.assert_array_equal(f["test"], fold["test"])
        assert np.isnan(pred[f["test"]]).all()
        pred[f["test"]] = f["real"]
assert np.isfinite(pred).all() and unchanged.sum() == 902
with np.load(E / "cmax_pipeline_crossfit587/oof.npz") as f:
    original = f["provenance"]
groups = np.array([r["scaffold"] for r in read(ids)["identities"]])
report = {}


for key, mask in [("all", np.ones(len(y), dtype=bool)), ("unchanged", unchanged)]:
    report[key] = dict(
        n=int(mask.sum()),
        original=10 ** abs(original[mask] - y[mask]).mean(),
        updated=10 ** abs(pred[mask] - y[mask]).mean(),
        comparison=paired_scaffold_interval(y[mask], original[mask], pred[mask], groups[mask]),
    )
(P / "result.json").write_text(json.dumps(report, indent=2))
