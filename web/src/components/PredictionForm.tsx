import { useEffect, useRef, useState, type FormEvent } from "react";
import { assetBase, engineClient } from "../data";
import type { Drug } from "../types";
import { useStructure } from "../structure";
import { PredictView } from "./workflows/PredictView";

const emptyIV = { parentKey: "", vdss: "", cl: "", source: "", reviewed: false };

export function PredictionForm({ active, examples }: { active: boolean; examples?: Drug[] }) {
  const [health, setHealth] = useState<Awaited<ReturnType<typeof engineClient.health>> | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [smiles, setSmiles] = useState("");
  const [name, setName] = useState("");
  const [dose, setDose] = useState("100");
  const [iv, setIV] = useState<typeof emptyIV | null>(null);
  const [referenceId, setReferenceId] = useState<string | null>("caffeine");
  const [result, setResult] = useState<Drug | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const revision = useRef(0);
  const editor = useRef<HTMLTextAreaElement>(null);
  const resultRef = useRef<HTMLElement>(null);
  const entered = smiles.trim();
  const structure = result?.smiles ?? entered;
  const known = examples?.find((d) => d.smiles === structure);
  const parsed = useStructure(active && !known ? structure : "");
  const drawing = known ? { src: assetBase + "structures/" + known.id + ".png", formula: known.formula, mass: known.mw } : parsed;
  const reference = examples?.find((d) => d.id === referenceId);
  const profile = result ?? reference;
  const amount = Number(dose);

  useEffect(() => {
    if (!active) return;
    let current = true;
    setHealth(null);
    engineClient.health().then((status) => { if (current) setHealth(status); });
    return () => { current = false; };
  }, [active, attempt]);
  useEffect(() => () => { revision.current++; }, []);
  useEffect(() => { if (result) resultRef.current?.focus(); }, [result]);

  if (!active) return null;

  function edited() {
    revision.current++;
    setReferenceId(null);
    setResult(null);
    setError("");
    setBusy(false);
  }

  function loadExample(drug?: Drug) {
    edited();
    setSmiles(drug?.smiles ?? "");
    setName(drug?.name ?? "");
    setDose(String(drug?.dose ?? 100));
    setIV(null);
    setReferenceId(drug?.id ?? null);
    editor.current?.focus();
  }

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!health?.live || busy) return;
    if (!entered) return setError("Enter the parent compound’s SMILES.");
    if (!Number.isFinite(amount) || amount <= 0 || amount > 100000)
      return setError("Enter a dose greater than 0 and at most 100,000 mg.");
    if (iv && !health.measuredIV) return setError("The connected engine does not accept human IV measurements.");
    if (iv && (!iv.reviewed || !iv.source.trim() || !/^[A-Z]{14}-[A-Z]{10}-[A-Z]$/.test(iv.parentKey.trim()) ||
      ![Number(iv.vdss), Number(iv.cl)].every((n) => Number.isFinite(n) && n > 0)))
      return setError("Check the parent InChIKey, positive IV measurements and source review.");
    const submitted = ++revision.current;
    setError(""); setResult(null); setReferenceId(null); setBusy(true);
    try {
      const prediction = await engineClient.predict({
        smiles: entered, dose_mg: amount, route: "oral", name: name.trim() || undefined,
        measured_iv: iv ? [{ parent_inchikey: iv.parentKey.trim(), vdss_l_kg: Number(iv.vdss),
          cl_ml_min_kg: Number(iv.cl), source: iv.source.trim(), source_verified: true }] : undefined,
      });
      if (revision.current === submitted) setResult(prediction);
    } catch (err) {
      if (revision.current === submitted) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (revision.current === submitted) setBusy(false);
    }
  }

  const engineStatus = busy ? "Prediction running" : health === null ? "Connecting to engine" :
    health.live ? "Engine online" : "Engine offline";
  const canRun = !!health?.live && !!entered && !busy;

  return <div className="prediction-desk">
    <div className="desk-title"><h1>SMILES prediction</h1>
      <span role="status" className="engine-status" data-live={health?.live || undefined}><i />{engineStatus}</span></div>
    <div className="desk-panes">
      <section className="input-pane" aria-labelledby="input-heading">
        <div className="pane-heading"><h2 id="input-heading">Compound input</h2>
          {examples?.length ? <select className="load-example" aria-label="Load example into inputs" value=""
            onChange={(e) => loadExample(examples.find((d) => d.id === e.target.value))}>
            <option value="" disabled>Load example</option>
            {examples.map((d) => <option key={d.id} value={d.id}>{d.name} · {d.dose} mg</option>)}
          </select> : null}</div>
        <form className="prediction-form" onSubmit={submit} onChange={edited}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !e.nativeEvent.isComposing) {
              e.preventDefault();
              if (canRun) e.currentTarget.requestSubmit();
            }
          }}>
          <div className="editor-label"><label htmlFor="smiles">Parent SMILES</label>
            {(entered || name || iv) && <button className="text-button" type="button" onClick={() => loadExample()}>Clear inputs</button>}</div>
          <textarea ref={editor} autoFocus id="smiles" rows={3} maxLength={2000} required spellCheck={false}
            placeholder="Paste a SMILES string" autoCapitalize="off" autoComplete="off" value={smiles}
            onChange={(e) => {
              if (known && name === known.name) setName("");
              setSmiles(e.target.value);
              setIV(null);
            }} />
          <div className="dose-row"><label htmlFor="dose">Oral dose</label>
            <div className="quantity"><input id="dose" type="number" min="0" max="100000" step="any" required
              aria-label="Oral dose (mg)" value={dose} onChange={(e) => setDose(e.target.value)} /><span>mg</span></div></div>
          <label className="name-field">Compound name <span>(optional)</span><input maxLength={200} value={name} onChange={(e) => setName(e.target.value)} /></label>
          {(health?.measuredIV || iv !== null) && <fieldset className="iv-fields"><legend>Human IV evidence</legend>
            <label className="check"><input type="checkbox" checked={iv !== null}
              onChange={(e) => setIV(e.target.checked ? { ...emptyIV } : null)} /> Use measured clearance and VDss</label>
            {iv && <div className="iv-record">
              {([["parentKey", "Source parent InChIKey"], ["vdss", "IV VDss (L/kg)"], ["cl", "IV CL (mL/min/kg)"],
                ["source", "Source and table, page or record"]] as const).map(([field, label]) =>
                <label key={field}>{label}<input required id={"iv-" + field} type={field === "cl" || field === "vdss" ? "number" : "text"}
                  step="any" maxLength={field === "source" ? 1024 : undefined} value={iv[field]}
                  onChange={(e) => setIV({ ...iv, [field]: e.target.value, reviewed: false })} /></label>)}
              <label className="check"><input type="checkbox" required checked={iv.reviewed}
                onChange={(e) => setIV({ ...iv, reviewed: e.target.checked })} /> I checked the parent, human IV measurements and units in this source.</label>
            </div>}</fieldset>}
          <div className="run-controls"><button className="submit" disabled={!canRun} type="submit" aria-keyshortcuts="Meta+Enter Control+Enter">
            <i aria-hidden="true" />{busy ? "Predicting…" : "Run prediction"}</button>
            <kbd aria-hidden="true">{/Mac|iPhone|iPad/.test(window.navigator.platform) ? "⌘" : "Ctrl"} Enter</kbd></div>
          {health && !health.live && <p className="offline">{engineClient.apiConfigured() ? <>The live engine is unavailable. <button type="button" onClick={() => { setHealth(null); setAttempt(attempt + 1); }}>Retry connection</button></> : "This build has no live engine."} Explore an <a href="#compound/caffeine">example compound</a> or use the <a href="#quickstart">command-line quickstart</a>.</p>}
          {error && <p role="alert" className="error">{error}</p>}
        </form>
      </section>
      <section className={"output-pane" + (result ? " live-result" : "")} ref={resultRef} tabIndex={-1}
        aria-label={result ? "Prediction result" : reference ? "Stored reference profile" : "Structure preview"}>
        <div className="pane-heading"><h2>{result ? "Live prediction" : reference ? "Stored reference profile" : "Structure preview"}</h2>
          {reference && !entered && <button className="text-button" type="button" onClick={() => loadExample(reference)}>Use these inputs</button>}
        </div>
        {profile ? <PredictView key={result ? "live" : referenceId} drug={profile}
          structureSrc={result ? drawing?.src : assetBase + "structures/" + profile.id + ".png"} /> :
          <div className="structure-review">
            <h3>{name.trim() || "Input structure"}</h3>
            <div className="structure-canvas" aria-live="polite">
              {!entered ? <p>Enter a parent SMILES to view its structure.</p> :
                drawing ? <img src={drawing.src} alt={"2D chemical structure of " + (name.trim() || "the entered SMILES")} /> :
                <p>{drawing === null ? "No 2D preview available for this SMILES." : "Reading structure…"}</p>}
            </div>
            {drawing && <dl className="structure-properties">
              <div><dt>Molecular formula</dt><dd>{drawing.formula}</dd></div>
              <div><dt>Molar mass</dt><dd>{drawing.mass.toFixed(2)} g/mol</dd></div>
            </dl>}
            {(entered || busy) && <p className="caption">{busy ? "Calculating peak concentration and the plasma profile…" :
              "Run prediction to calculate peak concentration and the plasma profile."}</p>}
          </div>}
      </section>
    </div>
  </div>;
}
