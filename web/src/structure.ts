import { useEffect, useRef, useState } from "react";

export interface Drawing {
  src: string;
  formula: string;
  mass: number;
}

export interface StructureReply {
  smiles: string;
  drawing: Drawing | null;
}

export function useStructure(smiles: string) {
  const worker = useRef<Worker | null>(null);
  const [reply, setReply] = useState<StructureReply | null>(null);

  useEffect(() => () => { worker.current?.terminate(); worker.current = null; }, []);
  useEffect(() => {
    if (!smiles) return;
    let active = true;
    const timer = setTimeout(() => {
      try {
        const parser = worker.current ??= new Worker(new URL("./structure.worker.ts", import.meta.url), { type: "module" });
        parser.onmessage = ({ data }: MessageEvent<StructureReply>) => {
          if (active && data.smiles === smiles) setReply(data);
        };
        parser.onerror = () => {
          parser.terminate();
          worker.current = null;
          if (active) setReply({ smiles, drawing: null });
        };
        parser.postMessage(smiles);
      } catch {
        if (active) setReply({ smiles, drawing: null });
      }
    }, 180);
    return () => { active = false; clearTimeout(timer); };
  }, [smiles]);

  return reply?.smiles === smiles ? reply.drawing : undefined;
}
