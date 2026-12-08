import type { Drug } from "../types";

export function fmt(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "—";
  if (value !== 0 && Math.abs(value) < 0.001) return value.toExponential(2);
  return String(Number(value.toPrecision(3)));
}

/** Simplified 34-compartment body schematic. */
export function BodyGraph({ drug }: { drug: Drug }) {
  const renal = drug.primaryEnzyme === "renal";
  return (
    <div className="bgraph">
      <div className="bg-lane">
        <span className="lab">absorb</span>
        <span className="nd">stomach</span><span className="arr">→</span>
        <span className="nd">duodenum</span><span className="arr">→</span>
        <span className="nd">jejunum</span><span className="arr">→</span>
        <span className="nd">ileum</span><span className="arr">→</span>
        <span className="nd">colon</span>
      </div>
      <div className="bg-lane">
        <span className="lab">portal</span>
        <span className="nd">gut wall</span>
        <span className="nd">spleen</span>
        <span className="nd">pancreas</span><span className="arr">→</span>
        <span className="nd clear">liver {drug.primaryEnzyme && !["renal", "not_reported"].includes(drug.primaryEnzyme) ? drug.primaryEnzyme : ""}</span>
      </div>
      <div className="bg-lane">
        <span className="lab">central</span>
        <span className="nd blood">lung</span><span className="arr">→</span>
        <span className="nd blood">arterial</span><span className="arr">→</span>
        <span className="nd blood">venous</span>
      </div>
      <div className="bg-lane">
        <span className="lab">perfuse</span>
        <span className="nd">brain</span>
        <span className="nd">heart</span>
        <span className={"nd" + (renal ? " clear" : "")}>kidney{renal ? " · GFR" : ""}</span>
        <span className="nd">muscle</span>
        <span className="nd">adipose</span>
      </div>
      <div className="bg-lane">
        <span className="lab">perm-lim</span>
        <span className="nd perm">skin</span>
        <span className="nd perm">bone</span>
        <span className="nd perm">testes</span>
        <span className="nd perm">spleen-x</span>
      </div>
    </div>
  );
}
