"""Keep the measured IV model card in sync with the paired predictions."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_measured_iv_card_matches_paired_replay():
    card = json.loads((ROOT / "data/model_card.json").read_text())["optional_measured_iv"]
    manifest = json.loads((ROOT / "models/direct_pk/measured_iv_cmax.meta.json").read_text())
    assert card["version"] == manifest["version"]
    cv = card["development_scaffold_cross_validation"]
    report = json.loads((ROOT / cv["source"]).read_text())
    replay = runpy.run_path(str(ROOT / manifest["trained_on"]["fit_script"]))["replay"]()
    for key in ("n_compounds", "n_scaffolds"):
        assert cv[key] == report[key] == replay[key]
    for key in ("proxy", "separate", "paired"):
        for metric, value in replay[key].items():
            assert report[key][metric] == pytest.approx(value)

    model = report["separate"]
    assert cv["folds"] == len(model["fold_aafe"])
    assert cv["measured_iv_aafe"] == round(model["aafe"], 5)
    assert cv["previous_proxy_aafe"] == round(report["proxy"]["aafe"], 5)
    assert cv["within_twofold"] == model["within_two"]
    assert cv["above_tenfold"] == model["over_ten"]
    assert cv["geometric_predicted_over_observed"] == round(
        model["geometric_predicted_over_observed"], 5
    )
    assert cv["aafe_ratio_vs_previous_proxy"] == round(report["paired"]["aafe_ratio"], 5)
    assert cv["paired_scaffold_bootstrap_95_ci"] == [
        round(bound, 5) for bound in report["paired"]["scaffold_ci95"]
    ]
    assert manifest["holdout_metric"]["value"] == pytest.approx(model["aafe"])
