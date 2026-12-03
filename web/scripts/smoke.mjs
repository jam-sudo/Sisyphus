/* Headless smoke test: mount the built bundle in jsdom with the real
   engine data and assert each workflow renders without throwing.
   Run after `npm run build`:  node scripts/smoke.mjs                  */
import { JSDOM } from "jsdom";
import { readFileSync, readdirSync } from "node:fs";
import { pathToFileURL } from "node:url";

const data = readFileSync(new URL("../dist/data/console_data.json", import.meta.url), "utf8");
const bundle = readdirSync(new URL("../dist/assets/", import.meta.url)).find((f) => f.endsWith(".js"));
if (!bundle) throw new Error("no built JS bundle in dist/assets — run `npm run build` first");

const dom = new JSDOM(`<!DOCTYPE html><html><body><div id="root"></div></body></html>`, {
  url: "http://localhost/",
  pretendToBeVisual: true,
});
const { window } = dom;
globalThis.window = window;
globalThis.document = window.document;
globalThis.localStorage = window.localStorage;
for (const k of [
  "HTMLElement", "Node", "Element", "SVGElement", "Event", "MouseEvent",
  "CustomEvent", "MutationObserver", "DocumentFragment", "Text", "requestAnimationFrame",
  "cancelAnimationFrame",
]) {
  globalThis[k] = window[k];
}
globalThis.getComputedStyle = window.getComputedStyle.bind(window);

const errors = [];
const origError = console.error;
console.error = (...a) => {
  errors.push(a.join(" "));
  origError(...a);
};

let resolvePrediction;
let predictionBody;
let healthChecked = false; // only a build with VITE_API_URL probes the live engine
globalThis.fetch = async (url, options) => {
  if (String(url).endsWith("/health")) {
    healthChecked = true;
    return { ok: true, json: async () => ({ version: "0.4.0", supports_measured_iv: true }) };
  }
  if (String(url).endsWith("/predict")) {
    predictionBody = JSON.parse(options.body);
    return new Promise((resolve) => { resolvePrediction = resolve; });
  }
  return {
    ok: true,
    status: 200,
    json: async () => JSON.parse(data),
    text: async () => data,
  };
};

const root = document.getElementById("root");

async function settle(ms = 60) {
  await new Promise((r) => setTimeout(r, ms));
}

function assert(cond, msg) {
  if (!cond) {
    console.error("ASSERT FAILED:", msg);
    process.exitCode = 1;
  } else {
    console.log("  ✓", msg);
  }
}

// click a nav button by its label text, then settle
async function clickNav(label) {
  const btn = [...document.querySelectorAll(".nav button")].find((b) =>
    b.textContent.trim().startsWith(label)
  );
  if (!btn) throw new Error("nav button not found: " + label);
  btn.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
}
async function clickTab(idx) {
  const tabs = [...document.querySelectorAll(".tabs button")];
  tabs[idx]?.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
}

await import(pathToFileURL(new URL(`../dist/assets/${bundle}`, import.meta.url).pathname));
await settle(120); // allow data fetch + first render

console.log("default (predict / Caffeine):");
assert(root.textContent.includes("Sisyphus"), "brand renders");
assert(root.textContent.includes("Caffeine"), "default drug Caffeine renders");
assert(root.textContent.includes("Cmax") || root.querySelector(".statcell"), "endpoint stats render");
assert(root.querySelector("svg.chart"), "concentration-time chart renders");
assert(root.textContent.includes("in domain"), "AD badge renders");
assert(!root.textContent.includes("split-conformal"), "no invalid conformal claim renders");
assert(!root.textContent.includes("external holdout"), "development set is not labeled external holdout");
assert(document.querySelector('input[type="number"]')?.disabled, "preset dose cannot be rescaled");
assert(root.textContent.includes("Dose/AUC"), "24h exposure proxy is labeled without CL/F claim");
assert(document.querySelector(".btn-run")?.textContent.includes("View prediction"), "preset action identifies frozen prediction");
if (!healthChecked) {
  assert(root.textContent.includes("Live engine not deployed in this build"), "static build explains live-engine state");
  assert(document.querySelector('.content a[href="/#quickstart"]'), "static build links to CLI usage");
}
document.querySelector(".btn-run").click();
await settle();
assert(!document.querySelector(".btn-run")?.textContent.includes("solving"), "preset action does not simulate a solve");
assert(JSON.parse(data).drugs.every((d) =>
  "doseOverAuc0t" in d.disposition && !("clf" in d.disposition)
), "all presets use the corrected disposition contract");
const caffeine = JSON.parse(data).drugs.find((d) => d.id === "caffeine");
await clickTab(1);
const activeWeights = Object.entries(caffeine.weights).filter(([, weight]) => weight != null && weight > 0);
assert(root.textContent.includes(`${activeWeights.length}-track meta-learner`), "meta track count matches applied weights");
assert(activeWeights.every(([name, weight]) => root.textContent.includes(`${name} ${(weight * 100).toFixed(0)}%`)), "meta weights match prediction data");
await clickTab(3);
assert(root.textContent.includes("timing not measured") && !root.textContent.includes("0.402 s"), "model stages do not claim fabricated timings");

const WF = ["predict", "benchmark"];
for (const w of WF) {
  await clickNav(w);
  const tabCount = document.querySelectorAll(".tabs button").length;
  let ok = true;
  for (let i = 0; i < tabCount; i++) {
    await clickTab(i);
    const hasContent = document.querySelector(".content").textContent.trim().length > 20;
    if (!hasContent) ok = false;
  }
  assert(ok && tabCount > 0, `workflow "${w}" renders all ${tabCount} tab(s)`);
}

// benchmark scatter reflects the current development cache
await clickNav("benchmark");
await clickTab(0);
assert(document.querySelector(".tabs button")?.textContent.includes(`N=${JSON.parse(data).benchmark.n_development}`), "development tab uses current cohort size");
assert(document.querySelector(".content h5")?.textContent.includes(`N = ${JSON.parse(data).benchmark.n_development}`), "benchmark header uses current cohort size");
const circles = document.querySelectorAll(".content svg.chart circle");
const expectedPoints = JSON.parse(data).benchmark.scatter.length;
assert(circles.length === expectedPoints, `benchmark scatter renders ${circles.length} points (${expectedPoints} expected)`);

if (process.env.SMOKE_LIVE_RACE) {
  await clickNav("predict");
  const picker = document.querySelector(".rail-fields select");
  picker.value = "custom";
  picker.dispatchEvent(new window.Event("change", { bubbles: true }));
  await settle();
  const smiles = document.querySelector("input.smiles");
  const setInput = (value) => {
    Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(smiles, value);
    smiles.dispatchEvent(new window.Event("input", { bubbles: true }));
  };
  setInput("CCO");
  await settle();
  document.querySelector(".btn-run").click();
  await settle();
  assert(!!resolvePrediction, "live request started");
  setInput("CCN");
  await settle();
  resolvePrediction({ ok: true, json: async () => ({ ...JSON.parse(data).drugs[0], name: "Stale result" }) });
  await settle();
  assert(!root.textContent.includes("Stale result"), "old live response cannot replace edited inputs");

  document.querySelector(".iv-fields input[type=checkbox]").click();
  await settle();
  const inputs = document.querySelectorAll(".iv-fields .inp");
  for (const [i, value] of ["QUSNBJAOOMFDIB-UHFFFAOYSA-N", "1", "5", "Reviewed fixture, row 2"].entries()) {
    Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(inputs[i], value);
    inputs[i].dispatchEvent(new window.Event("input", { bubbles: true }));
    await settle();
  }
  document.querySelector(".iv-fields label:last-child input").click();
  await settle();
  document.querySelector(".btn-run").click();
  await settle();
  assert(predictionBody.measured_iv?.[0]?.source_verified === true, "live request includes reviewed IV evidence");
  resolvePrediction({ ok: true, json: async () => ({
    ...caffeine, primaryCmax: { method: "measured_iv", mgL: 42.42 },
    measuredIV: predictionBody.measured_iv, residualInterval90: null, cmax90ci: null,
  }) });
  await settle();
  assert(root.querySelector(".content").textContent.includes("IV-informed oral") &&
    root.querySelector(".content").textContent.includes("Reviewed fixture, row 2"), "IV headline exposes its source");
  assert(!root.querySelector(".content").textContent.includes("Meta band"), "IV point carries no Meta interval");
  setInput("CCO");
  await settle();
  assert(!document.querySelector(".iv-fields input[type=checkbox]").checked, "editing the structure clears IV evidence");
}

const realErrors = errors.filter(
  (e) => !/Warning:|act\(|StrictMode|defaultProps|deprecated/i.test(e)
);
assert(realErrors.length === 0, `no runtime console errors (${realErrors.length})`);
if (realErrors.length) realErrors.forEach((e) => console.log("    !", e.slice(0, 200)));

console.log(process.exitCode ? "\nSMOKE: FAIL" : "\nSMOKE: PASS");
