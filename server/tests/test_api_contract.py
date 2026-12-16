"""Production HTTP input contract is oral-only and resource bounded."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from server.app import app


def test_predict_rejects_iv_before_running_engine():
    client = TestClient(app)
    response = client.post(
        "/predict", json={"smiles": "CCO", "dose_mg": 10.0, "route": "iv"}
    )
    assert response.status_code == 422


def test_predict_rejects_nonpositive_dose_and_extra_fields():
    client = TestClient(app)
    assert client.post(
        "/predict", json={"smiles": "CCO", "dose_mg": 0, "route": "oral"}
    ).status_code == 422
    assert client.post(
        "/predict",
        json={"smiles": "CCO", "dose_mg": 10, "route": "oral", "unknown": True},
    ).status_code == 422


def test_predict_rejects_oversized_smiles():
    client = TestClient(app)
    response = client.post(
        "/predict", json={"smiles": "C" * 2001, "dose_mg": 10, "route": "oral"}
    )
    assert response.status_code == 422


def test_predict_rejects_missing_engine_even_with_meta_cmax(monkeypatch):
    monkeypatch.setattr(
        "server.app.predict",
        lambda *args, **kwargs: SimpleNamespace(
            cmax_prediction=SimpleNamespace(), engine_simulation=None,
        ),
    )
    response = TestClient(app).post(
        "/predict", json={"smiles": "CCO", "dose_mg": 10, "route": "oral"}
    )
    assert response.status_code == 500
    assert response.json()["detail"] == "Engine prediction unavailable."


def test_predict_reports_24h_exposure_proxy_as_such():
    response = TestClient(app).post(
        "/predict", json={"smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "dose_mg": 100}
    )
    assert response.status_code == 200
    body = response.json()
    assert "clf" not in body["disposition"]
    assert body["disposition"]["doseOverAuc0t"] == pytest.approx(
        body["dose"] / body["meta"]["auc"], rel=1e-5
    )


def test_reviewed_iv_selects_oral_point_and_preserves_meta_and_engine():
    client = TestClient(app)
    payload = {"smiles": "CCO", "dose_mg": 10}
    row = dict(
        parent_inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        vdss_l_kg=1,
        cl_ml_min_kg=5,
        source="Synthetic test fixture, row 1",
        source_verified=True,
    )
    baseline = client.post("/predict", json=payload).json()
    response = client.post("/predict", json={**payload, "measured_iv": [row]})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["primaryCmax"]["mgL"] == pytest.approx(0.13609269252156742, rel=1e-5)
    assert result["primaryCmax"]["method"] == result["endpointSources"]["cmax"] == "measured_iv"
    assert baseline["primaryCmax"]["mgL"] == baseline["meta"]["cmax"]
    for key in ("meta", "curve", "engineDiagnostics", "tracks", "weights", "disposition", "pkfit"):
        assert result[key] == baseline[key]
    assert result["measuredIV"] == [row]
    assert all(result[k] is None for k in ("residualInterval90", "parameterInterval90", "cmax90ci"))
    for suffix in (".json", ".meta.json"):
        key = f"models/direct_pk/measured_iv_cmax{suffix}"
        assert key not in baseline["artifactProvenance"]
        assert len(result["artifactProvenance"][key]) == 64

    records = [
        row,
        row | {"vdss_l_kg": 2, "cl_ml_min_kg": 50},
        row | {"vdss_l_kg": 4, "cl_ml_min_kg": 1},
    ]
    repeat = client.post("/predict", json={**payload, "measured_iv": records}).json()
    assert repeat["primaryCmax"]["mgL"] == pytest.approx(0.0890100044035713, rel=1e-5)
    assert repeat["measuredIV"] == records

    for patch in (
        {"vdss_l_kg": None}, {"cl_ml_min_kg": True}, {"cl_ml_min_kg": -1}, {"source": ""},
        {"source_verified": False}, {"parent_inchikey": "QUSNBJAOOMFDIB-UHFFFAOYSA-N"},
        {"cl_l_h": 1}, {"source_verified": 1},
    ):
        response = client.post("/predict", json={**payload, "measured_iv": [row | patch]})
        assert response.status_code in (400, 422), patch


def test_model_info_identifies_conditional_iv_version():
    info = TestClient(app).get("/model-info").json()["optional_measured_iv"]
    assert info["version"] == "v2_measured_human_iv"
    assert info["interval"] is None
    assert info["development_scaffold_cross_validation"]["measured_iv_aafe"] == pytest.approx(
        1.95629
    )
