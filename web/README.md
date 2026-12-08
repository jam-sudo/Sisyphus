# Sisyphus PBPK workbench

The home page opens a fixed-dose compound profile. `/app/` and `#predict` open the prediction workspace. Old console bookmarks can still restore their example or cohort. The development benchmark and July 2026 temporal challenge have separate URLs, source data and cohort summaries.

## Develop

```bash
cd web
npm ci
npm run dev
npm run build
npm run smoke
```

A production build reads the public API URL from `.env.production`. Set `VITE_API_URL` to a compatible FastAPI endpoint for local live predictions. With an empty URL, example profiles and evaluation data still work.

## Data

`scripts/gen_console_data.py` writes eight strict single-dose predictions and their RDKit structures to `web/public/`. Each profile's curve, peak time, half-life and AUC come from its recorded engine solve. The hybrid peak is a separate estimate. The prediction workspace starts with an empty editor alongside a labeled caffeine reference. Loading an example copies its SMILES and dose into the editor. Editing the input clears the previous output. Custom structure depictions and molar masses use OpenChemLib in a browser worker. Only Run prediction (or Ctrl/⌘ + Enter) sends the input to the engine. The API result carries its own formula, endpoints, interval sources and any reviewed human IV evidence.

Development results use the published benchmark summary and its paired bootstrap. The historical temporal results come from `data/validation/prospective_N28_current_engine_2026-07-05.json`. Neither cohort provides an independent evaluation of the current model.

## GitHub Pages

Run `npm run build:pages` in `web/` to update the repository's `app/` bundle and root `index.html`. Both entry points use the same assets and data. Commit these files with the source changes. Branch-based Pages serves the build from `main`.

`npm run smoke` checks the built bundle against the public data. Set `SMOKE_LIVE_RACE=1` with a live-configured build to exercise request races, API errors, IV source review and result provenance against a test transport.
