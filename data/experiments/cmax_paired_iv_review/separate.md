# Oral Cmax with measured human IV disposition

[Predictions](separate_predictions.csv) · [Results](separate_result.json) · [Recalculation](separate.py) · [Input contract](../../../server/README.md#measured-iv-inputs)

The measured IV path predicts oral parent Cmax when the caller has reviewed human IV records for that parent. The model takes 26 structural descriptors and two measurements. It uses the median of log10 VDss in L/kg and the median of log10 systemic CL in mL/min/kg. Every record must contain both values and match the full parent InChIKey. The regression estimates log10 Cmax per mg of oral parent dose. The API converts this to mg/L using the requested dose.

The previous regression reduced both inputs to a single two-hour disposition proxy. Both fits use standardized Huber regression with the same settings. Only the conditional point estimate changes. Structure-only predictions, the engine simulation, eligibility checks and the absence of a calibrated interval for this point remain unchanged.

## Paired development results

We kept the [original outcomes and five folds](iv_predictions.csv). Each of the 362 compounds was evaluated with its scaffold excluded from training. The full-data coefficients are for inference. They did not generate the cross-validation scores.

| Metric | Two-hour proxy | Separate VDss and CL |
|---|---:|---:|
| Average absolute fold error (AAFE) | 2.112 | 1.956 |
| Within twofold | 225/362 | 244/362 |
| Above tenfold | 21/362 | 17/362 |
| 90th percentile fold error | 4.892 | 4.581 |
| Geometric mean predicted/observed | 1.157 | 1.167 |

AAFE fell in each fold. The paired ratio was 0.926 (95% interval 0.893–0.960, 100,000 bootstrap draws of 267 scaffolds). Six errors above tenfold fell below the threshold and two new ones crossed it. The count difference alone gives weak evidence about rare errors. Average overprediction increased slightly.

These data informed model selection. IV and oral sources can share publications. The interval is conditional on the selected models and splits. No independent evaluation or individual dosing claim follows from these results.

## Verification and rollback

From the repository root, run `python data/experiments/cmax_paired_iv_review/separate.py` to recalculate the table and paired interval from the two CSV files. The scaffold numbers are grouping identifiers. The optional `--refit` check requires the original paired IV records, structure inventory and [fit environment](../../../models/direct_pk/measured_iv_cmax.meta.json). It verifies the held-out predictions and full-data coefficients without writing model files.

The [original weights](iv_model.json), [manifest](iv_model.meta.json), [calculation](measured_iv.py) and [results](iv_result.json) are preserved. To roll back the API, restore the previous server revision as a unit. The previous Space build pinned `daf01242594395ac545e8edd4b0c6c4f81e29920`. Its 27-input model is incompatible with the 28-input calculation. Check the model card and prediction provenance after switching. The original weight SHA-256 is `9724fc2ca7852bc00bdbda74fbd153706d8fd3ba7445ee61ed0adcd7116992b8`.
