import sys
from pathlib import Path
import numpy as np
from tabicl import TabICLRegressor
import torch
from threadpoolctl import threadpool_limits
from scripts.cmax_molformer import project

P = Path(__file__).resolve().parent
E = P.parent
A = E / "cmax_primary_recovery573"
sys.path.insert(0, str(E / "cmax_forecast_pool556"))
from experiment import read, decision, registry

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
d = read(decision)
rows = read(registry)["rows"]
with np.load(E / "cmax_structure_correction/inputs.npz") as f:
    x, y = [f[k][d["original_indices"]] for k in ("x", "y")]
np.testing.assert_array_equal(y, [r["observed"] for r in rows])
changes = read(P / "changes.json")
unchanged = np.array([r["name"] not in changes for r in rows])
assert unchanged.sum() == 902
for j, record in enumerate(rows):
    update = changes.get(record["name"])
    if update:
        old = np.log10(update["original_cmax_ng_ml"] * 0.001 / update["original_dose_mg"])
        np.testing.assert_allclose(y[j], old, rtol=0, atol=1e-6)
        y[j] = np.log10(update["cmax_ng_ml"] * 0.001 / update["dose_mg"])
with np.load(E / "cmax_eight_thread_evaluation423/features.npz") as f:
    sem = f["real"]
with np.load(A / "source.npz") as f:
    s, sy, tier = [f[k] for k in ("x", "y", "tier")]
with np.load(A / "decoded.npz") as f:
    ss = f["real"]
params = d["science"]["matched_parameters"] | {"n_estimators": 32}
assert params == read(E / "cmax_ensemble_count466/decision.json")["candidate_parameters"]
pred = np.full(len(y), np.nan)
with threadpool_limits(1):
    for i, fold in enumerate(d["folds"]):
        tr, te = [np.array(fold[k]) for k in ("train", "test")]
        checkpoint = P / f"fold_{i}.npz"
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        z, pca = project(x[:, :2048], x[:, 2048:], tr)
        native = np.column_stack([z, sem, np.zeros(len(y))]).astype(np.float32)
        proj = np.einsum("ij,kj->ik", s[:, :2048] - pca.mean_, pca.components_, optimize=False)
        matrix = np.vstack([native[tr], np.column_stack([proj, s[:, 2048:], ss, tier])]).astype(
            np.float32
        )
        m = TabICLRegressor(**params).fit(matrix, np.r_[y[tr], sy])
        pred[te] = m.predict(native[te], output_type="median")
        assert np.isfinite(pred[te]).all()
        with checkpoint.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, test=te, real=pred[te])
        checkpoint.with_suffix(".tmp").replace(checkpoint)
        print(i, flush=True)
assert np.isfinite(pred).all()
