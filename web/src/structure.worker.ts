import { Molecule } from "openchemlib";
import type { StructureReply } from "./structure";

self.onmessage = ({ data: smiles }: MessageEvent<string>) => {
  const reply: StructureReply = { smiles, drawing: null };
  try {
    const mol = Molecule.fromSmiles(smiles);
    if (mol.getAllAtoms() > 0) {
      const formula = mol.getMolecularFormula();
      const svg = mol.toSVG(460, 220, "structure", { autoCrop: true });
      reply.drawing = {
        src: "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg),
        formula: formula.formula,
        mass: formula.relativeWeight,
      };
    }
  } catch { /* The API independently checks submitted structures. */ }
  self.postMessage(reply);
};
