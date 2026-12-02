"""Screen the frozen registry window using protocol text and structural identities."""

import csv
import json
import re
from functools import lru_cache
from pathlib import Path

from scripts.multitask_pk_ablation import identity
from scripts.train_clf_vdf_models import load_data

P = Path(__file__).resolve().parent
E = P.parent


def read(p):
    return json.loads(p.read_text())


def write_csv(name, records):
    with (P / name).open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def main():
    rows = []
    for record in read(P / "registry.json")["studies"]:
        s = record["protocolSection"]
        arms = json.dumps(s["armsInterventionsModule"], ensure_ascii=False)
        rows.append(
            dict(
                study=s["identificationModule"]["nctId"],
                title=s["identificationModule"]["briefTitle"],
                status=s["statusModule"]["overallStatus"],
                registry_results=bool(record.get("hasResults")),
                dose_in_arm_text=bool(re.search(r"\d\s*mg\b", arms, re.I)),
                fasting_in_arm_text=bool(re.search(r"fasted|fasting", arms, re.I)),
            )
        )
    write_csv("screen.csv", rows)
    ident = lru_cache(None)(identity)
    pools = {
        "oral904": read(E / "cmax_smi_ted127/smiles.json")["identities"],
        "encoder_inventory": read(E / "cmax_assay_rebuild153/pool.json")["rows"],
        "supplemental117": [
            ident(r[0]["smiles"])
            for r in read(E / "cmax_verified_expansion590/source.json")["records"]
        ],
    }
    for name in ("xgboost_fup_v2", "xgboost_clint", "xgboost_peff", "xgboost_vdss", "xgboost_cmax"):
        category = "direct_pk" if name == "xgboost_cmax" else "adme"
        meta = read(Path("models") / category / (name + ".meta.json"))
        with Path(meta["trained_on"]["dataset_path"]).open() as f:
            pools[name] = [
                ident(r.get("canonical_smiles") or r["smiles"]) for r in csv.DictReader(f)
            ]
    for name, records in zip(("xgboost_clf", "xgboost_vdf"), load_data()):
        pools[name] = [ident(r["smiles"]) for r in records]
    for name, group in read(E / "cmax_clinical_eligibility483/audit.json")["cohorts"].items():
        pools[name] = [r for r in group["records"] if "ik14" in r]
    pools["clinical_replay43"] = [
        ident(r["smiles"]) for r in read(E / "cmax_pipeline_blend586/arms.json")
    ]
    sources = {
        k: {field: {r.get(field) for r in v} for field in ("ik14", "scaffold")}
        for k, v in pools.items()
    }
    result = []
    for name, matches in read(P / "name_lookup.json").items():
        if not isinstance(matches, list) or len(matches) != 1:
            continue
        r = matches[0]
        q = ident(r["SMILES"])
        result.append(
            dict(
                name=name,
                cid=r["CID"],
                ik14=q["ik14"],
                scaffold=q["scaffold"],
                parent_overlap=" | ".join(
                    k for k, ds in sources.items() if q["ik14"] in ds["ik14"]
                ),
                scaffold_overlap=" | ".join(
                    k for k, ds in sources.items() if q["scaffold"] in ds["scaffold"]
                ),
            )
        )
    write_csv("identity_screen.csv", result)


if __name__ == "__main__":
    main()
