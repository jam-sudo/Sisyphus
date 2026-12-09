import temporal from "../../../../data/validation/prospective_N28_current_engine_2026-07-05.json";
import developmentCI from "../../../../data/validation/4track_ci_2026-12-08_fup_boundary.json";
import type { BenchmarkData } from "../../types";
import { ScatterChart } from "../charts";
import { fmt } from "../panels";

export { temporal };
const repo = "https://github.com/jam-sudo/Sisyphus";
const julyFile = "/blob/main/data/validation/prospective_N28_current_engine_2026-07-05.json";

export function BenchmarkView({ data, isTemporal }: { data: BenchmarkData; isTemporal: boolean }) {
  const title = isTemporal ? "Temporal challenge" : "Development benchmark";
  const rows = isTemporal ? temporal.drugs : data.scatter;
  const groups = isTemporal ? [
    { n: temporal.n, aafe: temporal.overall.meta_aafe, pct_2fold: temporal.overall.pct_2fold },
    { n: temporal.in_domain.n, aafe: temporal.in_domain.meta_aafe, pct_2fold: temporal.in_domain.pct_2fold },
  ] : [data.overall.meta, data.in_domain.meta];
  const ratio = data.paired_meta_ml;
  const flaggedIn = data.scatter.filter((row) => row.in_ad).length;
  const source = repo + (isTemporal ? julyFile : "/blob/main/data/training/4track_holdout_predictions.json");
  const bounds = (slice: "overall" | "in_domain") => {
    if (isTemporal) return slice === "overall" ? "2.45–4.48" : "2.12–5.39";
    const ci = developmentCI[slice].meta;
    return ci.ci_95_low.toFixed(2) + "–" + ci.ci_95_high.toFixed(2);
  };
  return <article className="evidence">
    <div className="head e-head with-picker"><div><h1>{title}</h1>
      <label className="mobile-choose">Evaluation cohort<select value={isTemporal ? "temporal" : "development"}
        onChange={(e) => { window.location.hash = "benchmark/" + e.target.value; }}>
        <option value="development">Development benchmark</option><option value="temporal">Temporal challenge</option></select></label>
      <p className="sub">{isTemporal ? "FDA new molecular entities approved in 2024–2025 · July 2026 model" :
        "Retrospective oral Cmax · " + data.n_development + " compounds"}</p></div></div>
    <table className="bench-table"><caption>Hybrid prediction error</caption>
      <thead><tr><th>Group</th><th>N</th><th><abbr title="Absolute average fold error">AAFE</abbr></th><th>Within twofold</th></tr></thead>
      <tbody>{groups.map((s, i) => <tr key={i}><th scope="row">{i === 0 ? "All compounds" : "In domain"}</th>
        <td>{s.n}</td><td>{s.aafe.toFixed(3)}</td><td>{Math.round(s.pct_2fold * s.n / 100)}/{s.n} ({s.pct_2fold.toFixed(1)}%)</td></tr>)}</tbody></table>
    <p className="e-scope">{isTemporal ? "The July 2026 model was scored on these compounds. This cohort has since informed diagnosis. These results describe that historical model." :
      "These compounds informed model selection. An independent external AAFE is unavailable."}</p>
    <figure className="plot e-plot"><h2>Predicted vs observed C<sub>max</sub></h2><ScatterChart rows={rows} />
      <figcaption className="legend"><span><i className="dot" />Compound</span><span><i className="shade" />Twofold region</span>
        <span><i className="limit" />Threefold limits</span><span><i className="rule" />Equality</span></figcaption></figure>
    <p className="source"><a href={source}>Evaluation data ↗</a></p>
    <details className="trace"><summary>Compound-level observations ({rows.length})</summary>
      <div className="scroll" role="region" aria-label="Observed and predicted peaks" tabIndex={0}>
        <table><thead><tr><th>Compound</th><th>Observed (mg/L)</th><th>Hybrid (mg/L)</th></tr></thead><tbody>
          {rows.map((p) => <tr key={p.name}><th scope="row">{p.name}</th><td>{fmt(p.obs)}</td><td>{fmt(p.meta)}</td></tr>)}</tbody></table></div></details>
    <details className="trace"><summary>Track comparison and bootstrap intervals</summary>
      <table className="bench-table"><caption>All compounds</caption><thead><tr><th>Estimator</th><th>AAFE</th><th>Within twofold</th></tr></thead>
        <tbody>{(["meta", "engine", "ml"] as const).map((track) => {
          const aafe = isTemporal ? temporal.overall[`${track}_aafe`] : data.overall[track].aafe;
          const pct = isTemporal ? temporal.drugs.filter((p) => p[`${track}_fold`] <= 2).length * 100 / temporal.n : data.overall[track].pct_2fold;
          return <tr key={track}><th scope="row">{{ meta: "Hybrid", engine: "Engine", ml: "ML" }[track]}</th>
            <td>{aafe.toFixed(3)}</td><td>{pct.toFixed(1)}%</td></tr>;
        })}</tbody></table>
      <p className="caption">AAFE is the geometric mean of the absolute fold errors. A value of 1 means every prediction matches its observation.</p>
      <p className="caption">The 95% compound-bootstrap interval for hybrid AAFE is {bounds("overall")} overall and {bounds("in_domain")} in domain.
        {" "}{isTemporal ? "100,000" : developmentCI.n_bootstrap.toLocaleString("en-US")} resamples, seed {isTemporal ? 20260422 : developmentCI.seed}.</p>
      {!isTemporal && <><p className="caption">Paired Hybrid/ML AAFE ratio {ratio.ratio.toFixed(3)} (95% CI {ratio.ci_95_low.toFixed(3)}–{ratio.ci_95_high.toFixed(3)}). The intervals are conditional on model selection.</p>
        {flaggedIn !== data.in_domain.n && <p className="caption">The published in-domain summary uses {data.in_domain.n} compounds. The row-level file flags {flaggedIn} as in domain. The subgroup statistics above follow the published summary.</p>}</>}
      <p className="caption">{isTemporal ? <>Historical model scored on {temporal.provenance.date} · <a href={repo + "/tree/" + temporal.provenance.engine_head}>{temporal.provenance.engine_head}</a></> :
        "Development benchmark snapshot · " + developmentCI.computed_at.slice(0, 10)}</p>
      <p className="source"><a href={repo + (isTemporal ? "#diagnostic-and-consumed-evaluations" : "/blob/main/data/validation/4track_ci_2026-12-08_fup_boundary.json")}>Bootstrap methods and results ↗</a></p></details>
  </article>;
}
