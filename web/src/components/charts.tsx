import { useId, useLayoutEffect, useRef, useState, type PointerEvent } from "react";
import type { Pt } from "../pk";
import { fmt } from "./panels";

function useChartWidth() {
  const ref = useRef<SVGSVGElement>(null);
  const [width, setWidth] = useState(650);
  useLayoutEffect(() => {
    const svg = ref.current;
    if (!svg) return;
    const resize = () => {
      const size = Math.round(svg.getBoundingClientRect().width);
      if (size > 0) setWidth(size);
    };
    resize();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(resize);
    observer.observe(svg);
    return () => observer.disconnect();
  }, []);
  return { ref, width };
}

function ticks(max: number, count: number) {
  return Array.from({ length: count + 1 }, (_, i) => max * i / count);
}

function tickLabel(value: number) {
  return String(Number(value.toPrecision(3)));
}

function niceStep(value: number) {
  if (value <= 0) return 1;
  const unit = 10 ** Math.floor(Math.log10(value));
  return ([1, 2, 2.5, 5, 10].find((step) => step * unit >= value) ?? 10) * unit;
}

interface CurveProps {
  curve: Pt[];
  end: number;
  peak: number | null;
  peakTime: number | null;
  estimate: number | null;
  estimator: string;
}

export function ConcChart({ curve, end, peak, peakTime, estimate, estimator }: CurveProps) {
  const { ref, width } = useChartWidth();
  const clip = useId();
  const [cursor, setCursor] = useState<number | null>(null);
  const height = width < 480 ? 218 : 247;
  const left = 47, right = width - 18, top = 22, bottom = height - 42;
  const highest = Math.max(peak ?? 0, estimate ?? 0, ...curve.map((p) => p[1]));
  const step = niceStep(highest / 5);
  const count = Math.max(1, Math.ceil(highest * 1.14 / step));
  const x = (t: number) => left + t / end * (right - left);
  const y = (v: number) => bottom - v / (step * count) * (bottom - top);
  const path = curve.map(([t, c], i) => (i ? "L" : "M") + x(t) + "," + y(c)).join(" ");
  const showPeak = peakTime != null && peakTime <= end && peak != null;
  const peakRight = peakTime != null && x(peakTime) > right - 122;
  const peakLabelY = peak == null ? top : y(peak) - 11;
  let referenceLabelY = estimate == null ? top : Math.max(top + 3, y(estimate) - 6);
  if (showPeak && estimate != null && Math.abs(referenceLabelY - peakLabelY) < 20) {
    const below = Math.max(peakLabelY + 20, y(estimate) + 16);
    referenceLabelY = below <= bottom - 3 ? below : Math.min(peakLabelY - 20, y(estimate) - 6);
  }
  const mark = cursor === null ? undefined : curve.filter(([t]) => t <= end).reduce<Pt | undefined>(
    (best, p) => !best || Math.abs(p[0] - cursor) < Math.abs(best[0] - cursor) ? p : best, undefined);
  function move(e: PointerEvent<SVGSVGElement>) {
    const t = (e.clientX - e.currentTarget.getBoundingClientRect().left - left) * end / (right - left);
    setCursor(t >= 0 && t <= end ? t : null);
  }

  return <svg ref={ref} className="chart" viewBox={`0 0 ${width} ${height}`} role="img"
    aria-label={`Engine plasma concentration through ${end} hours. Engine peak ${fmt(peak)} mg/L.`}
    onPointerMove={move} onPointerLeave={() => setCursor(null)}>
    <defs><clipPath id={clip}><rect x={left} y={top} width={right - left} height={bottom - top} /></clipPath></defs>
    <text x={left} y={14}>mg/L</text>
    {ticks(count * step, count).map((v) => <g key={v}>
      <line className={v === 0 ? "axis" : "grid"} x1={left} x2={right} y1={y(v)} y2={y(v)} />
      <text x={left - 8} y={y(v) + 4} textAnchor="end">{tickLabel(v)}</text>
    </g>)}
    {ticks(end, end === 8 || width < 450 ? 4 : 6).map((t) => <g key={t}>
      <line className="axis" x1={x(t)} x2={x(t)} y1={bottom} y2={bottom + 4} />
      <text x={x(t)} y={bottom + 19} textAnchor="middle">{tickLabel(t)}</text>
    </g>)}
    <g clipPath={`url(#${clip})`}>
      {estimate != null && <line className="reference" x1={left} x2={right} y1={y(estimate)} y2={y(estimate)} />}
      <path className="curve" d={path} />
    </g>
    {showPeak && <g className="peak">
      <circle cx={x(peakTime)} cy={y(peak)} r={3.5} />
      <path d={`M${x(peakTime)},${y(peak)} l${peakRight ? -12 : 12},-12`} />
      <text className="annotation" x={x(peakTime) + (peakRight ? -15 : 15)} y={peakLabelY}
        textAnchor={peakRight ? "end" : "start"}>Engine peak {fmt(peak)}</text>
    </g>}
    {estimate != null && <text className="annotation" x={right - 2} y={referenceLabelY}
      textAnchor="end">{estimator} Cmax {fmt(estimate)}</text>}
    {mark && <g className="readout"><line x1={x(mark[0])} x2={x(mark[0])} y1={top} y2={bottom} />
      <circle cx={x(mark[0])} cy={y(mark[1])} r={3.2} />
      <text className="annotation" x={right} y={14} textAnchor="end">{tickLabel(mark[0])} h · {fmt(mark[1])} mg/L</text></g>}
    <text x={(left + right) / 2} y={height - 3} textAnchor="middle">Time after dose (h)</text>
  </svg>;
}

export interface Observation { name: string; obs: number; meta: number }

export function ScatterChart({ rows }: { rows: Observation[] }) {
  const { ref, width } = useChartWidth();
  const clip = useId();
  const height = width < 480 ? 244 : 272;
  const left = 64, right = width - 19, top = 14, bottom = height - 44;
  const points = rows.filter((p) => [p.obs, p.meta].every((v) => Number.isFinite(v) && v > 0));
  if (!points.length) return <p>No positive paired concentrations to plot.</p>;
  const logs = points.flatMap((p) => [Math.log10(p.obs), Math.log10(p.meta)]);
  const low = Math.min(...logs) - 0.14, high = Math.max(...logs) + 0.14;
  const x = (log: number) => left + (log - low) / (high - low) * (right - left);
  const y = (log: number) => bottom - (log - low) / (high - low) * (bottom - top);
  const decades = Array.from({ length: Math.floor(high) - Math.ceil(low) + 1 }, (_, i) => Math.ceil(low) + i);
  const fold = Math.log10(2);
  const threefold = Math.log10(3);
  return <svg ref={ref} className="chart scatter" viewBox={`0 0 ${width} ${height}`} role="img"
    aria-label={`Predicted and observed peak concentrations for ${points.length} compounds, both axes logarithmic. Compound-level data below.`}>
    <defs><clipPath id={clip}><rect x={left} y={top} width={right - left} height={bottom - top} /></clipPath></defs>
    {decades.map((d) => <g key={d}>
      <line className="grid" x1={x(d)} x2={x(d)} y1={top} y2={bottom} />
      <line className="grid" x1={left} x2={right} y1={y(d)} y2={y(d)} />
      <text x={x(d)} y={bottom + 18} textAnchor="middle">{tickLabel(10 ** d)}</text>
      <text x={left - 6} y={y(d) + 4} textAnchor="end">{tickLabel(10 ** d)}</text>
    </g>)}
    <g clipPath={`url(#${clip})`}>
      <polygon className="twofold" points={`${left},${y(low + fold)} ${right},${y(high + fold)} ${right},${y(high - fold)} ${left},${y(low - fold)}`} />
      {[threefold, -threefold].map((offset) => <line key={offset} className="threefold"
        x1={left} x2={right} y1={y(low + offset)} y2={y(high + offset)} />)}
      <line className="equality" x1={left} y1={bottom} x2={right} y2={top} />
      {points.map((p) => <circle key={p.name} cx={x(Math.log10(p.obs))} cy={y(Math.log10(p.meta))} r={3.5}>
        <title>{p.name} · observed {fmt(p.obs)} · predicted {fmt(p.meta)} mg/L</title></circle>)}
    </g>
    <path className="axis" d={`M${left},${top} V${bottom} H${right}`} />
    <text x={(left + right) / 2} y={height - 3} textAnchor="middle">Observed Cmax (mg/L)</text>
    <text transform={`translate(13 ${(top + bottom) / 2}) rotate(-90)`} textAnchor="middle">Predicted Cmax (mg/L)</text>
  </svg>;
}
