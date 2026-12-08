import { useEffect, useState } from "react";
import { assetBase, useConsoleData } from "../data";
import type { Drug } from "../types";
import { PredictionForm } from "./PredictionForm";
import { BenchmarkView, temporal } from "./workflows/BenchmarkView";
import { PredictView } from "./workflows/PredictView";

const repo = "https://github.com/jam-sudo/Sisyphus";
const example = "#compound/caffeine";
const development = "#benchmark/development";

function initialRoute() {
  if (window.location.hash || !window.location.pathname.endsWith("/app/")) return window.location.hash;
  try {
    const old = JSON.parse(localStorage.getItem("sisyphus_state") || "{}");
    if (localStorage.getItem("sisyphus_wf") === "benchmark") {
      return old?.benchSet === "temporal" ? "#benchmark/temporal" : development;
    }
    if (typeof old?.drugId === "string" && /^[a-z]+$/.test(old.drugId) && old.drugId !== "custom") return "#compound/" + old.drugId;
  } catch { /* Storage is optional. */ }
  return "#predict";
}

function Method({ quickstart }: { quickstart: boolean }) {
  return <article className="method-page">
    <h1>{quickstart ? "Command-line quickstart" : "Model and methods"}</h1>
    {!quickstart && <>
      <p>The whole-body PBPK engine compiles organ, blood-flow and clearance equations from a physiological graph. Its concentration curve describes a single oral dose.</p>
      <p>The hybrid model estimates peak plasma concentration by combining available engine, direct ML, clearance and distribution tracks. Reviewed human IV clearance and steady-state volume can inform a separate oral peak estimate.</p>
      <p>Empirical residual intervals describe errors on the development cohort. Parameter Monte Carlo intervals describe variation in a mechanistic simulation. Each interval has its own source.</p>
      <p><a href={repo + "#method"}>Model equations and prediction pipeline</a></p>
      <h2>Command-line quickstart</h2>
    </>}
    <p>Install the Python package and predict a single 100 mg oral dose of caffeine.</p>
    <pre><code>{'git clone https://github.com/jam-sudo/Sisyphus\ncd Sisyphus\npip install -e ".[dev,ml]"\nsisyphus predict --smiles "Cn1c(=O)c2c(ncn2C)n(C)c1=O" --dose 100'}</code></pre>
    <p><a href={repo + "#quickstart"}>Quickstart and CLI options</a></p>
    <h2>Research documentation</h2>
    <ul><li><a href="/Sisyphus_Preprint.pdf">Preprint (PDF)</a></li>
      <li><a href={repo + "/blob/main/docs/reproducibility.md"}>Reproducibility</a></li>
      <li><a href={repo + "/blob/main/docs/sbi_multi_drug_results.md"}>Simulation-based inference results</a></li>
      <li><a href={repo + "/blob/main/docs/engine_advantage_analysis.md"}>Engine performance analysis</a></li></ul>
  </article>;
}

export function App() {
  const { data, error, loading } = useConsoleData();
  const [route, setRoute] = useState(initialRoute);
  useEffect(() => {
    const imported = initialRoute();
    if (imported && !window.location.hash) window.history.replaceState(null, "", imported);
    const change = () => { setRoute(window.location.hash); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);
  const [page, id] = route.slice(1).split("/");
  const bench = ["benchmark", "evidence", "validation"].includes(page);
  const live = page === "predict" || page === "workflows";
  const help = ["method", "ideas", "quickstart"].includes(page);
  const profile = !bench && !live && !help;
  const isTemporal = bench && id === "temporal";
  const drug = data?.drugs.find((d) => d.id === id) ?? data?.drugs[0];
  const title = live ? "Predict from SMILES" : bench ? (isTemporal ? "Temporal challenge" : "Development benchmark") :
    help ? (page === "quickstart" ? "Command-line quickstart" : "Model and methods") : (drug?.name || "Compound profiles");
  useEffect(() => { document.title = title + " · Sisyphus PBPK"; }, [title]);

  const summary = data?.benchmark.overall.meta;

  function compoundLink(d: Drug) {
    return <a key={d.id} href={"#compound/" + d.id} aria-current={profile && drug?.id === d.id || undefined}>
      <span>{d.name}</span><span className="dose">{d.dose} mg</span></a>;
  }

  return <>
    <a href="#main" className="skip" onClick={(e) => {
      e.preventDefault(); document.getElementById("main")?.focus();
    }}>Skip to content</a>
    <header><div className={"wrap bar" + (live ? " console-bar" : "")}>
      <a href={example} className="brand"><img alt="" src={assetBase + "favicon.svg"} width="27" height="27" />Sisyphus</a>
      <span className="descriptor">Oral C<sub>max</sub> from structure and dose</span>
      <nav aria-label="Main navigation">
        <a className="predict-link" href="#predict" aria-current={live ? "page" : undefined}
          onClick={() => { if (live) document.getElementById("smiles")?.focus(); }}>Predict from SMILES</a>
        <a href={profile && drug ? "#compound/" + drug.id : example} aria-current={profile ? "page" : undefined}>Compounds</a>
        <a href={isTemporal ? "#benchmark/temporal" : development} aria-current={bench ? "page" : undefined}>Benchmark</a>
      </nav>
    </div></header>
    <div className={live ? "wrap console-shell" : "wrap shell"}>
      {!live && <aside aria-label={bench ? "Evaluation cohorts" : "Example compounds"}>
        {bench ? <><div className="index-cap"><span>Evaluation cohorts</span><span>N</span></div>
          <div className="index"><a href={development} aria-current={!isTemporal || undefined}>Development<span className="dose">{data?.benchmark.n_development}</span></a>
            <a href="#benchmark/temporal" aria-current={isTemporal || undefined}>Temporal<span className="dose">{temporal.n}</span></a></div></> :
          <><div className="index-cap"><span>Example compounds</span><span>Dose</span></div>
            <div className="index">{data?.drugs.map(compoundLink)}</div>
            <p className="aside-note">Each example uses a fixed oral dose. <a href="#predict">Predict from SMILES</a> to use your own structure or dose.</p></>}
      </aside>}
      <main id="main" tabIndex={-1}>
        <PredictionForm active={live} examples={data?.drugs} />
        {!live && (help ? <Method quickstart={page === "quickstart"} /> :
          !data || !drug ? <div role="status"><h1>Compound workbench</h1>
            <p>{loading ? "Loading example and benchmark data…" : error}</p>
            {!loading && <button onClick={() => window.location.reload()}>Reload data</button>}</div> :
          bench ? <BenchmarkView data={data.benchmark} isTemporal={isTemporal} /> :
          <PredictView drug={drug} examples={data.drugs} />)}
        {profile && summary && <p className="source">In the development cohort, {Math.round(summary.n * summary.pct_2fold / 100)} of {summary.n} hybrid peaks were within twofold of the observed C<sub>max</sub>. <a href={development}>Inspect benchmark</a></p>}
      </main>
    </div>
    <footer><div className="wrap"><span>{data?.meta_info.engine ?? "Sisyphus PBPK"} · Research use</span>
      <div className="links"><a href="#method">Method</a><a href="#quickstart">CLI</a>
        <a href="/Sisyphus_Preprint.pdf">Preprint</a><a href={repo}>Source code</a></div></div></footer>
  </>;
}
