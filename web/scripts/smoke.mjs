/* Headless smoke test: mount the built bundle in jsdom with the real
   engine data and assert each workflow renders without throwing.
   Run after `npm run build`:  node scripts/smoke.mjs                  */
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";
import { readFileSync, readdirSync } from "node:fs";
import { Worker } from "node:worker_threads";
import { once } from "node:events";
import { pathToFileURL } from "node:url";

const data = readFileSync(new URL("../dist/data/console_data.json", import.meta.url), "utf8");
const entry = readFileSync(new URL("../dist/index.html", import.meta.url), "utf8");
const bundle = entry.match(/src="\.\/assets\/([^"]+\.js)"/)?.[1];
if (!bundle) throw new Error("no built JS bundle in dist/assets — run `npm run build` first");

const assets = new URL("../dist/assets/", import.meta.url);
const structureFile = readdirSync(assets).find((name) => /^structure\.worker-.*\.js$/.test(name));
assert.ok(structureFile, "built structure worker");
const parser = new Worker(`
  const { parentPort, workerData } = require("node:worker_threads");
  globalThis.self = globalThis;
  self.location = new URL(workerData);
  self.postMessage = (value) => parentPort.postMessage(value);
  import(workerData).then(() => parentPort.on("message", data => self.onmessage({ data })));
`, { eval: true, workerData: new URL(structureFile, assets).href });
try {
  for (const smiles of ["CCO", "C1CC"]) {
    const response = once(parser, "message");
    parser.postMessage(smiles);
    const [reply] = await response;
    assert.equal(reply.smiles, smiles);
    if (smiles === "CCO") {
      assert.equal(reply.drawing.formula, "C2H6O");
      assert.equal(reply.drawing.mass.toFixed(2), "46.07");
      assert.match(reply.drawing.src, /^data:image\/svg\+xml/);
    } else {
      assert.equal(reply.drawing, null);
    }
  }
} finally {
  await parser.terminate();
}

const dom = new JSDOM(`<!DOCTYPE html><html><body><div id="root"></div></body></html>`, {
  url: "http://localhost/",
  pretendToBeVisual: true,
});
const { window } = dom;
window.scrollTo = () => {};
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
console.error = (...args) => { errors.push(args.join(" ")); };
let reply;
let body;
let checks = 0;
globalThis.fetch = async (url, options) => {
  if (String(url).endsWith("/health")) {
    checks++;
    return { ok: true, json: async () => ({ version: "0.4.0", supports_measured_iv: true }) };
  }
  if (String(url).endsWith("/predict")) {
    body = JSON.parse(options.body);
    return new Promise((resolve) => { reply = resolve; });
  }
  assert.match(String(url), /data\/console_data.json$/);
  return { ok: true, json: async () => JSON.parse(data) };
};

const { drugs, benchmark } = JSON.parse(data);
const caffeine = drugs.find((d) => d.id === "caffeine");
const root = document.getElementById("root");
const find = (selector) => {
  const el = root.querySelector(selector);
  assert.ok(el, selector);
  return el;
};
const settle = () => new Promise((resolve) => setTimeout(resolve, 30));
async function navigate(hash) {
  window.location.hash = hash;
  await settle();
}
async function select(selector, value) {
  const field = find(selector);
  field.value = value;
  field.dispatchEvent(new window.Event("change", { bubbles: true }));
  await settle();
}
async function input(selector, value) {
  const field = find(selector);
  Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), "value").set.call(field, value);
  field.dispatchEvent(new window.Event("input", { bubbles: true }));
  await settle();
}
await import(pathToFileURL(new URL(`../dist/assets/${bundle}`, import.meta.url).pathname));
await settle();

assert.equal(find("h1").textContent, "Caffeine");
assert.equal(find(".metric strong").textContent, caffeine.meta.cmax.toFixed(2));
assert.equal(find(".index").children.length, drugs.length);
assert.match(find(".interval").textContent, /development residual/);
assert.match(find(".domain").textContent, /Within structural domain/);
assert.equal(find(".profile").querySelector("input"), null);
assert.equal(root.querySelector("button[type=submit]"), null);
assert.ok(drugs.every((d) => "doseOverAuc0t" in d.disposition && !("clf" in d.disposition)));
assert.match(root.textContent, /Dose\/AUC/);
assert.match(root.textContent, /Mass balance error/);
assert.equal(find(".meta-tables table tbody").children.length, Object.keys(caffeine.tracks).length);
for (const [i, weight] of Object.values(caffeine.weights).entries())
  assert.equal(find(".meta-tables table tbody").children[i].lastElementChild.textContent, Math.round(weight * 100) + "%");
assert.equal(find(".scroll tbody").children.length, caffeine.curve.t.length);
const annotations = Array.from(root.querySelectorAll(".chart text.annotation"), (t) => Number(t.getAttribute("y")));
assert.ok(Math.abs(annotations[0] - annotations[1]) >= 19, "peak and estimator labels have separate baselines");
await navigate("#compound/propranolol");
await select("#estimator", "ml");
assert.equal(find(".metric strong").textContent, "0.177");
const refY = Number(find(".reference").getAttribute("y1"));
assert.ok(refY > Number(find("clipPath rect").getAttribute("y")));
find(".window button:last-child").click();
await settle();
assert.match(find("svg.chart").getAttribute("aria-label"), /24 hours/);
assert.equal(find(".window button:last-child").getAttribute("aria-pressed"), "true");
assert.doesNotMatch(find(".interval").textContent, /residual/);
await navigate("#compound/atorvastatin");
assert.match(find(".domain").textContent, /Outside structural domain/);

await navigate("#benchmark/development");
assert.equal(find("h1").textContent, "Development benchmark");
assert.equal(root.querySelectorAll(".scatter circle").length, benchmark.scatter.length);
const slope = (line) => (line.y2 - line.y1) / (line.x2 - line.x1);
const guides = [...root.querySelectorAll(".scatter .equality, .scatter .threefold")].map((line) =>
  Object.fromEntries(["x1","x2","y1","y2"].map((key) => [key, Number(line.getAttribute(key))])));
assert.equal(guides.length, 3);
assert.ok(guides.every((line) => Math.abs(slope(line) - slope(guides[0])) < 1e-10));
assert.match(find(".bench-table").textContent, /34\/73 \(46\.6%\)/);
assert.match(find(".bench-table").textContent, /26\/59 \(44\.1%\)/);
for (const p of root.querySelectorAll(".scatter circle")) {
  const rect = find(".scatter clipPath rect");
  for (const [axis, size] of [["x", "width"], ["y", "height"]]) {
    const n = Number(p.getAttribute("c" + axis));
    const start = Number(rect.getAttribute(axis));
    assert.ok(n > start && n < start + Number(rect.getAttribute(size)));
  }
}
await select(".mobile-choose select", "temporal");
assert.equal(window.location.hash, "#benchmark/temporal");
assert.equal(find("h1").textContent, "Temporal challenge");
assert.equal(root.querySelectorAll(".scatter circle").length, 28);
assert.match(find(".bench-table").textContent, /6\/16 \(37.5%\)/);
assert.match(find(".e-scope").textContent, /historical model/);
await navigate("#validation");
assert.equal(find("h1").textContent, "Development benchmark");
await navigate("#quickstart");
assert.match(find("pre").textContent, /sisyphus predict/);

find('nav a[href="#predict"]').click();
await settle();
const smiles = find("#smiles");
assert.equal(document.activeElement, smiles);
assert.equal(smiles.value, "");
assert.equal(find(".output-pane .pane-heading h2").textContent, "Stored reference profile");
assert.match(find(".output-pane .profile").textContent, /Caffeine/);
assert.equal(root.querySelector(".live-result"), null);
assert.ok(find("button[type=submit]").disabled);
find(".output-pane .text-button").click(); await settle();
assert.equal(find("#smiles").value, caffeine.smiles);
assert.equal(find("#dose").value, String(caffeine.dose));
await input("#dose", "50");
assert.equal(root.querySelector(".output-pane .metric"), null);
assert.match(find(".structure-canvas img").src, /structures\/caffeine\.png$/);
await select(".load-example", "midazolam");
assert.equal(find("#dose").value, "5");
assert.match(find(".output-pane .profile").textContent, /Midazolam/);
await input("#smiles", "CCO");
assert.equal(find(".name-field input").value, "");
find(".editor-label .text-button").click(); await settle();
assert.equal(find("#smiles").value, "");
assert.equal(find("#dose").value, "100");
assert.equal(root.querySelector(".output-pane .metric"), null);
const run = () => find("button[type=submit]").click();
if (!checks) {
  assert.ok(find("button[type=submit]").disabled);
  assert.ok(find('.offline a[href="#quickstart"]'));
}
if (process.env.SMOKE_LIVE_RACE) {
  assert.ok(checks > 0);
  await input("#smiles", "CCO");
  run(); await settle();
  const oldReply = reply;
  assert.equal(body.smiles, "CCO");
  await input("#smiles", "CCN");
  run(); await settle();
  oldReply({ ok: true, json: async () => ({ ...caffeine, name: "Stale result" }) });
  await settle();
  assert.doesNotMatch(root.textContent, /Stale result/);
  assert.ok(find(".submit").disabled);
  reply({ ok: false, status: 422, json: async () => ({ detail: "Invalid SMILES" }) });
  await settle();
  assert.equal(find('[role="alert"]').textContent, "Invalid SMILES");

  find(".iv-fields input[type=checkbox]").click(); await settle();
  for (const [id, val] of Object.entries({ parentKey: "QUSNBJAOOMFDIB-UHFFFAOYSA-N", vdss: "1", cl: "5", source: "Reviewed fixture, row 2" }))
    await input("#iv-" + id, val);
  find(".iv-record input[type=checkbox]").click(); await settle();
  run(); await settle();
  assert.equal(body.measured_iv[0].source_verified, true);
  reply({ ok: true, json: async () => ({ ...caffeine, id: "custom", name: "Live compound", smiles: "CCN",
    primaryCmax: { method: "measured_iv", mgL: 42.42 }, measuredIV: body.measured_iv }) });
  await settle();
  assert.match(find(".live-result").textContent, /IV-informed oral/);
  assert.match(find(".iv-source").textContent, /Reviewed fixture, row 2/);
  assert.equal(find(".metric strong").textContent, "42.4");
  assert.doesNotMatch(find(".interval").textContent, /residual/);
  assert.equal(root.querySelector(".live-result img"), null);
  await select("#estimator", "hybrid");
  assert.equal(find(".metric strong").textContent, caffeine.meta.cmax.toFixed(2));
  await navigate("#benchmark/temporal");
  assert.equal(root.querySelector("#smiles"), null);
  await navigate("#predict");
  assert.equal(find("#smiles").value, "CCN");
  assert.equal(document.activeElement, find("#smiles"));
  assert.match(find(".live-result").textContent, /Live compound/);
  await input("#smiles", "CCO");
  assert.equal(find(".iv-fields input[type=checkbox]").checked, false);
  assert.equal(root.querySelector(".live-result"), null);
}
assert.deepEqual(errors, []);
console.log("Smoke passed: compound profiles, both cohorts, charts, source data and prediction form.");
