import { useState } from "react";
import type { Drug, Estimator } from "../../types";
import { assetBase } from "../../data";
import { displayedCmax, engineCurve } from "../../pk";
import { ConcChart } from "../charts";
import { BodyGraph, fmt } from "../panels";

const labels: Record<Estimator, string> = {
  hybrid: "Hybrid", engine: "Engine", ml: "ML", clf: "CL/F", vdss: "VDss", measured_iv: "IV-informed",
};

interface ProfileProps {
  drug: Drug;
  examples?: Drug[];
  structureSrc?: string;
}

export function PredictView({ drug, examples, structureSrc }: ProfileProps) {
  const [choice, setChoice] = useState<Estimator | null>(null);
  const [longWindow, setLongWindow] = useState(false);
  const curve = engineCurve(drug);
  const duration = curve[curve.length - 1]?.[0] ?? 0;
  const end = longWindow ? duration : Math.min(duration, 8);
  const primary = drug.primaryCmax?.method;
  const singleTrack = primary === "engine" || primary === "ml" || primary === "clf" || primary === "vdss";
  const options: Estimator[] = [];
  if (primary === "measured_iv") options.push("measured_iv");
  if (!singleTrack) options.push("hybrid");
  for (const k of ["engine", "ml", "clf", "vdss"] as const) {
    if (drug.tracks[k] != null && (k === "engine" || k === "ml" || k === primary)) options.push(k);
  }
  const method = choice && options.includes(choice) ? choice : singleTrack ? primary : options[0];
  const value = displayedCmax(drug, method);
  const usesIV = method === "measured_iv";
  const residual = method === "hybrid" && primary !== "measured_iv"
    ? drug.residualInterval90 ?? (drug.intervalSource === "development_empirical_residual" ? drug.cmax90ci : null) : null;
  const parameterInterval = method === "engine" ? drug.parameterInterval90 : null;
  const Heading = examples ? "h1" : "h2";
  const image = examples ? assetBase + "structures/" + drug.id + ".png" : structureSrc;

  return <article className="profile">
    <div className={"head" + (examples ? " with-picker" : "")}><div>
      <Heading>{drug.name}</Heading>
      {examples && <label className="mobile-choose">Example compound<select value={drug.id}
        onChange={(e) => { window.location.hash = "compound/" + e.target.value; }}>
        {examples.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></label>}
      <p className="sub">{drug.dose} mg · Single oral dose</p>
    </div><figure className="mol">
      {image && <img src={image} alt={drug.name + " chemical structure"} />}
      <figcaption><b>{drug.formula}</b><small>{drug.mw} g/mol</small></figcaption></figure></div>

    <div className="result-line"><label htmlFor="estimator">Estimator</label>
      <select id="estimator" className="method-select" value={method} onChange={(e) => setChoice(e.target.value as Estimator)}>
        {options.map((k) => <option key={k} value={k}>{labels[k]}</option>)}</select>
      <span className="metric" aria-live="polite"><span>C<sub>max</sub></span><strong>{fmt(value)}</strong><span>mg/L</span></span></div>
    <p className="interval">{residual ? <>Nominal 90% development residual interval <b>{fmt(residual[0])}–{fmt(residual[1])} mg/L</b></> :
      parameterInterval ? <>90% parameter Monte Carlo interval <b>{parameterInterval.map(fmt).join("–")} mg/L</b></> :
      "No validated interval is available for this estimator."}</p>
    <p className={"domain" + (drug.inDomain ? "" : " flagged")}>{drug.inDomain ? "Within structural domain" : "Outside structural domain"} · Confidence uncalibrated
      {drug.adFlags.length > 0 && <> · {drug.adFlags.join(", ")}</>}</p>
    {usesIV && <div className="iv-source"><strong>IV-informed oral C<sub>max</sub></strong>
      {drug.measuredIV?.map((r, i) => <p key={i}>Human IV VDss {r.vdss_l_kg} L/kg · CL {r.cl_ml_min_kg} mL/min/kg<br />{r.source}</p>)}
      <p>Structure-only hybrid estimate {fmt(drug.meta.cmax)} mg/L.</p></div>}

    <figure className="plot"><div className="fig-head"><h2>Plasma concentration</h2>
      {duration > 8 && <div className="window" role="group" aria-label="Time after dose">
        {[false, true].map((long) => <button type="button" key={String(long)} aria-pressed={longWindow === long}
          onClick={() => setLongWindow(long)}>0–{long ? duration : 8} h</button>)}</div>}</div>
      {end > 0 ? <ConcChart curve={curve} end={end} peak={drug.tracks.engine} peakTime={drug.meta.tmax}
        estimator={labels[method]} estimate={method === "engine" ? null : value} /> : <p>No concentration profile available.</p>}
      <figcaption className="caption">Single-dose PBPK engine curve.{method !== "engine" && " The dashed line marks the selected peak estimate."}</figcaption>
    </figure>

    <div className="meta-tables">
      <section className="block"><h3>Engine-derived endpoints</h3><dl className="values">
        <div><dt>Time to peak</dt><dd>{fmt(drug.meta.tmax)} h</dd></div>
        <div><dt>Half-life</dt><dd>{fmt(drug.meta.thalf)} h</dd></div>
        <div><dt>AUC, 0–{duration} h</dt><dd>{fmt(drug.meta.auc)} mg·h/L</dd></div>
      </dl></section>
      <section className="block"><h3>{singleTrack ? "Model components" : "Hybrid components"}</h3>
        <table><thead><tr><th scope="col">Track</th><th scope="col">Cmax (mg/L)</th><th scope="col">Weight</th></tr></thead><tbody>
          {(["engine", "ml", "clf", "vdss"] as const).map((k) => <tr key={k}><th scope="row">{labels[k]}</th>
            <td>{fmt(drug.tracks[k])}</td><td>{drug.weights[k] == null ? "—" : Math.round(drug.weights[k] * 100) + "%"}</td></tr>)}</tbody></table>
      </section>
    </div>
    <details className="trace"><summary>SMILES and concentration data</summary>
      <p className="smiles">{drug.smiles}</p><div className="scroll" tabIndex={0} role="region" aria-label="Engine concentration data">
        <table><thead><tr><th>Time (h)</th><th>Engine concentration (mg/L)</th></tr></thead>
          <tbody>{curve.map(([t, c], i) => <tr key={i}><td>{t}</td><td>{c}</td></tr>)}</tbody></table></div></details>
    <details className="trace"><summary>Disposition and body graph</summary>
      <dl className="values secondary">
        <div><dt>Dose/AUC<sub>0–{duration}h</sub></dt><dd>{fmt(drug.disposition.doseOverAuc0t)} L/h</dd></div>
        <div><dt>Steady-state volume</dt><dd>{fmt(drug.disposition.vdss)} L/kg</dd></div>
        <div><dt>Unbound plasma fraction</dt><dd>{fmt(drug.disposition.fup)}</dd></div>
        <div><dt>Intrinsic clearance</dt><dd>{fmt(drug.disposition.clint)} µL/min/10⁶ cells</dd></div>
        <div><dt>Fitted absorption rate</dt><dd>{fmt(drug.pkfit.ka)} h⁻¹</dd></div>
      </dl><h3>Whole-body model</h3><p className="caption">Schematic of the 34-compartment graph. Shading identifies blood pools and clearing organs. Dashed outlines mark permeability-limited compartments.</p>
      <BodyGraph drug={drug} /></details>
    <details className="trace"><summary>Model stages and provenance</summary>
      <dl className="values secondary"><div><dt>Structure</dt><dd>{drug.type} · {drug.mw} g/mol</dd></div>
        <div><dt>Observation node</dt><dd>{drug.engineDiagnostics?.observationNode ?? "—"}</dd></div>
        <div><dt>ODE solver</dt><dd>{drug.engineDiagnostics == null ? "—" : drug.engineDiagnostics.solverSuccess ? "Converged" : "Failed"}</dd></div>
        <div><dt>Mass balance error</dt><dd>{fmt(drug.engineDiagnostics?.massBalanceError)}</dd></div>
        <div><dt>Direct ML estimate</dt><dd>{fmt(drug.tracks.ml)} mg/L</dd></div>
        <div><dt>Primary Cmax source</dt><dd>{drug.primaryCmax?.method ?? drug.endpointSources?.cmax ?? "—"}</dd></div>
      </dl><p className="caption">The engine solves the physiological graph. The hybrid model combines available track estimates using a weighted geometric mean. Its weights were selected on the development cohort.</p>
      <p className="caption">Structural domain flags identify compounds outside the screening criteria. Confidence estimates have no independent calibration.</p>
      {drug.artifactProvenance && <dl className="artifacts">{Object.entries(drug.artifactProvenance).map(([file, hash]) =>
        <div key={file}><dt>{file}</dt><dd>{hash}</dd></div>)}</dl>}</details>
  </article>;
}
