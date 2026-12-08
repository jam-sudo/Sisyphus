import { useEffect, useRef, useState, type FormEvent } from "react";
import { engineClient } from "../data";
import type { Drug } from "../types";
import { PredictView } from "./workflows/PredictView";

const emptyIV = { parentKey: "", vdss: "", cl: "", source: "", reviewed: false };

export function PredictionForm({ active }: { active: boolean }) {
  const [health, setHealth] = useState<Awaited<ReturnType<typeof engineClient.health>> | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [smiles, setSmiles] = useState("");
  const [name, setName] = useState("");
  const [dose, setDose] = useState("100");
  const [iv, setIV] = useState<typeof emptyIV | null>(null);
  const [result, setResult] = useState<Drug | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const revision = useRef(0);
  const resultRef = useRef<HTMLDivElement>(null);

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
    setResult(null);
    setError("");
    setBusy(false);
  }

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!health?.live || busy) return;
    const amount = Number(dose);
    if (!smiles.trim()) return setError("Enter the parent compound’s SMILES.");
    if (!Number.isFinite(amount) || amount <= 0 || amount > 100000)
      return setError("Enter a dose greater than 0 and at most 100,000 mg.");
    if (iv && !health.measuredIV) return setError("The connected engine does not accept human IV measurements.");
    if (iv && (!iv.reviewed || !iv.source.trim() || !/^[A-Z]{14}-[A-Z]{10}-[A-Z]$/.test(iv.parentKey.trim()) ||
      ![Number(iv.vdss), Number(iv.cl)].every((n) => Number.isFinite(n) && n > 0)))
      return setError("Check the parent InChIKey, positive IV measurements and source review.");
    const submitted = ++revision.current;
    setError(""); setResult(null); setBusy(true);
    try {
      const prediction = await engineClient.predict({
        smiles: smiles.trim(), dose_mg: amount, route: "oral", name: name.trim() || undefined,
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

  return <>
    <div className="head form-head"><div><h1>Predict from SMILES</h1>
      <p className="sub">Estimate peak plasma concentration after a single oral dose.</p></div></div>
    <form className="prediction-form" onSubmit={submit} onChange={edited}>
      <label htmlFor="smiles">Parent SMILES</label>
      <textarea autoFocus id="smiles" rows={2} maxLength={2000} required spellCheck={false}
        autoCapitalize="off" autoComplete="off" value={smiles} onChange={(e) => { setSmiles(e.target.value); setIV(null); }} />
      <div className="form-row">
        <label>Oral dose (mg)<input id="dose" type="number" min="0" max="100000" step="any" value={dose} required onChange={(e) => setDose(e.target.value)} /></label>
        <label>Compound name <span>(optional)</span><input maxLength={200} value={name} onChange={(e) => setName(e.target.value)} /></label>
      </div>
      {(health?.measuredIV || iv !== null) && <fieldset className="iv-fields"><legend>Human IV measurements</legend>
        <label className="check"><input type="checkbox" checked={iv !== null}
          onChange={(e) => setIV(e.target.checked ? { ...emptyIV } : null)} /> Use reviewed human IV data</label>
        {iv && <div className="iv-record">
          {([["parentKey", "Source parent InChIKey"], ["vdss", "IV VDss (L/kg)"], ["cl", "IV CL (mL/min/kg)"],
            ["source", "Source and table, page or record"]] as const).map(([field, label]) =>
            <label key={field}>{label}<input required id={"iv-" + field} type={field === "cl" || field === "vdss" ? "number" : "text"}
              step="any" maxLength={field === "source" ? 1024 : undefined} value={iv[field]}
              onChange={(e) => setIV({ ...iv, [field]: e.target.value, reviewed: false })} /></label>)}
          <label className="check"><input type="checkbox" required checked={iv.reviewed}
            onChange={(e) => setIV({ ...iv, reviewed: e.target.checked })} /> I checked the parent, human IV measurements and units in this source.</label>
        </div>}</fieldset>}
      <button className="submit" disabled={!health?.live || busy} type="submit">{busy ? "Predicting…" : "Run prediction"}</button>
      <span role="status" className="form-status">{busy ? "Solving the oral profile…" : health === null ? "Checking engine availability…" : ""}</span>
      {health && !health.live && <p className="offline">{engineClient.apiConfigured() ? <>The live engine is unavailable. <button type="button" onClick={() => { setHealth(null); setAttempt(attempt + 1); }}>Retry connection</button></> : "This build has no live engine."} Explore an <a href="#compound/caffeine">example compound</a> or use the <a href="#quickstart">command-line quickstart</a>.</p>}
      {error && <p role="alert" className="error">{error}</p>}
    </form>
    {result && <div className="live-result" ref={resultRef} tabIndex={-1} aria-label="Prediction result"><PredictView drug={result} /></div>}
  </>;
}
