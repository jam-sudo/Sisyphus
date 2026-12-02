# Measured IV disposition and oral Cmax

Evaluate all 362 exact structure matches from experiment 568 in their original five scaffold folds. Use measured human IV VDss in L/kg and CL in mL/min/kg, combined by the existing two-hour disposition proxy at 70 kg. Primary model uses that proxy and the 26 public non-fingerprint descriptors. Fit the same standardized Huber estimator (alpha 1, max_iter 500) with and without the IV input. Compare also with held-out predictions from model 575 and Meta on the same rows. Repeat the published five-assay diagnostic on the full paired cohort as a secondary comparison. Report paired scaffold-bootstrap intervals, fold scores and the 73 cases outside the earlier 289-case diagnostic separately. Evaluate original labels. This is a development study requiring measured inputs at prediction time.

Review every arm for the 58 shared extreme residuals. Record explicit source-supported corrections, confirmed source values and unresolved information separately. Do not exclude difficult compounds or substitute metabolite concentrations. Confirming a source value does not establish comparability of formulations or dosing conditions.

## Run the research predictor

From a checkout with the project dependencies installed, run the following smoke example.

```sh
PYTHONPATH=src python data/experiments/cmax_paired_iv_review/measured_iv.py predict \
  --smiles CCO --dose-mg 10 --vdss-l-kg 1 --cl-ml-min-kg 5
```

The prediction command uses the fitted coefficients in `iv_model.json`. Rebuilding the training runs and registry screen requires the original local research archives, including the five development folds, compound and publication inventories, and model checkpoints. The arm ledger links to the original publications.
