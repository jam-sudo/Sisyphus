import type { Drug, Estimator } from "./types";

export type Pt = [number, number];

export function engineCurve(d: Drug): Pt[] {
  return d.curve.t.map((t, i) => [t, d.curve.c[i]]);
}

export function displayedCmax(d: Drug, method: Estimator): number | null {
  if (method === "measured_iv") return d.primaryCmax?.mgL ?? null;
  if (method === "hybrid") return d.meta.cmax;
  return d.tracks[method];
}
