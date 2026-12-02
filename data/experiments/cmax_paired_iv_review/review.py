"""Record arm-level source adjudications and preserve unresolved concentrations."""

import csv
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

p = Path(__file__).resolve().parent
e = p.parent
archive = json.loads((e / "cmax_source_algebra472/audit.json").read_text())
outliers = list(csv.DictReader((e / "cmax_pipeline_crossfit587/shared_tenfold_errors.csv").open()))
names = {r["name"] for r in outliers}
meta = {
    a.findtext("MedlineCitation/PMID"): a
    for a in ET.parse(p / "pubmed.xml").findall("PubmedArticle")
}
# Primary-source table, abstract or regulatory section and the matched worksheet row.
confirmed = {
    1774: "Table 2 image, group I (normal renal function), parent flutamide mean 53.4 ng/mL.",
    3586: "Table 1 image, water/oral arm, 14 micrograms/L; grapefruit arm reported separately.",
    3585: "Table 1; zero enhancer arm. 8.8 nmol/L times 670.855 g/mol gives 5.90 ng/mL for parent saquinavir.",
    173: "Table 1; albendazole before ritonavir, 15.3 micrograms/L.",
    2367: "Table 1; mebendazole before ritonavir, 31 micrograms/L.",
    420: "Table 2; Chinese group, atorvastatin geometric mean.",
    423: "Table 2; atorvastatin alone.",
    425: "Table 1; day 1 atorvastatin alone, parent form.",
    427: "Table 2; Caucasian group, atorvastatin geometric mean.",
    428: "Table 2; Japanese group, atorvastatin geometric mean.",
    501: "Day 1 bedaquiline, 4.10 micrograms/mL.",
    502: "Day 1 bedaquiline, 3.57 micrograms/mL.",
    1425: "Table 3; 100 mg eluxadoline arm.",
    1426: "Table 2; eluxadoline alone, treatment A.",
    1428: "Table 2; normal hepatic function comparison arm.",
    3912: "Table 1; tetrabenazine parent geometric mean.",
    1165: "Table 1; deutetrabenazine parent geometric mean.",
    662: "Table 1; fasted geometric mean 3.33 micrograms/mL.",
    663: "Table 2; healthy comparison group geometric mean 3.37 micrograms/mL.",
    2219: "Table 2; baseline-corrected serum levothyroxine, capsule. Matrix is serum.",
    3348: "Table 2; parent after 360 mg without alcohol.",
    3349: "Table 1; parent after 360 mg orally.",
    3386: "Table 2; 400 mg rifaximin polymorph alpha, 3.54 ng/mL. Amorphous form gives 15.01 ng/mL.",
    3290: "Table 1; raloxifene geometric mean. Verify accompanying treatment before primary eligibility.",
    2384: "Table 1; fasting conventional MAOS suspension.",
    2385: "Table 2; fasting conventional Megace OS suspension.",
    1847: "Table 1; single-dose GABA.",
    2775: "Table 2; 50 mg nintedanib alone.",
    3123: "Table 1; water treatment, also reproduced in abstract.",
    3125: "Table 1; fasting reference mean.",
    3434: "Abstract; 30 mg risedronate, 5.1 ng/mL.",
    2792: "Abstract; 13 mg oral solution, parent GTN, 0.42 ng/mL.",
    469: "Abstract; oral capsule, 0.14 micrograms/mL. Matrix is serum.",
    2783: "Table 1; capsule, 7.81 micrograms/mL. Dose 1 mg/kg; fixed 70 mg is approximate.",
    1296: "Single-dose table; 2 mg oral suspension, 0.231 micrograms/mL.",
    2939: "Single-dose paritaprevir table; 300 mg, 120 ng/mL.",
    1509: "Table 2; 4 mg erdafitinib alone.",
    383: "Abstract; control astemizole Cmax, 0.74 ng/mL.",
    3228: "Abstract; 37.56 ng/mL. Report describes 750 mg pyrantel pamoate; parent-dose basis unresolved.",
    2429: "FDA section 12.3 Table 4; fasted Lialda delayed-release. Separate from immediate-release evaluation.",
    2819: "FDA section 12.3; 7.2 mg in healthy adults; lower-dose peaks often unquantifiable.",
    3877: "FDA section 12.3; healthy fasted parent 4.4 ng/mL. The 610 ng/mL value is telotristat.",
}
corrections = {
    3084: "Table 1; parent 112 pg/mL = 0.112 ng/mL. The active metabolite is 2829 ng/mL.",
    3011: "Table 1; parent 2959 pg/mL = 2.959 ng/mL; 20 mg hydrochloride corresponds to about 16.4 mg base.",
}
context = {
    2218: "Abstract pools four studies and reports tablet mean 67.6 ng/mL. Arm-specific 73.7 requires the source table.",
    1775: "Abstract rounds parent to 0.02 micrograms/mL; workbook has 15 ng/mL. Urological inpatients. Obtain the original table.",
    3981: "Crohn disease; meal at 3 hours; three formulations. Do not use as a healthy fasted reference.",
    3796: "Alzheimer disease patients. Concentration was taken from a plot in the workbook.",
    4089: "Extended-release treprostinil. Hepatic impairment study with a healthy comparison arm.",
    3584: "10 mg/kg sapropterin dihydrochloride; study compared intact/dissolved and fed/fasted. Verify weight and mass basis.",
    3387: "Reference and generic rifaximin have distinct exposure; confirm arm-specific formulation and concentration.",
    2651: "500 mg reference replicate. Parent MMF and MPA were assayed separately; absolute Cmax is unavailable in the abstract.",
    2652: "500 mg reference replicate. Resolve period and verify parent MMF separately from MPA.",
    3378: "Study includes both healthy volunteers and TB patients. Verify which group supplied this value.",
    324: "Parent assay range 0.02 to 5 ng/mL; calibration range does not verify the reported peak.",
    658: "Study dose is 10 mg N-butylscopolamine bromide. Confirm parent equivalent and the reference-arm peak.",
    104: "Acarbose source is a review; recover original parent assay rather than total radioactivity.",
    649: "Secondary publication; recover the original concentration table.",
    374: "Workbook reports digitization (figure 1); identify parent vs DHA, oral arm and error from reading the figure.",
}
assert not (
    confirmed.keys() & corrections.keys()
    or context.keys() & (confirmed.keys() | corrections.keys())
)
selected = []
for r in archive["arms"]:
    if r["name"] not in names:
        continue
    row = r["row"]
    pmid = str(r["pmid"] or "")
    source = "https://pubmed.ncbi.nlm.nih.gov/" + pmid + "/" if pmid else r["reference"]
    assert not pmid or pmid in meta
    state = (
        "source_value_matched"
        if row in confirmed
        else "normalized_in_research_copy"
        if row in corrections
        else "specific_issue_pending"
        if row in context
        else "original_arm_value_pending"
    )
    note = (
        confirmed.get(row)
        or corrections.get(row)
        or context.get(row)
        or "Citation and workbook arm linked. Exact concentration, units and arm context require corroboration."
    )
    selected.append(
        dict(
            name=r["name"],
            workbook=r["workbook"],
            row=row,
            source=source,
            reported_dose_mg=r["raw_dose"],
            workbook_cmax_ng_ml=r["raw_cmax"],
            formulation=r["formulation"],
            decision=state,
            evidence=note,
        )
    )
assert set(r["name"] for r in selected) == names and len(names) == 58
assert {r["row"] for r in selected}.issuperset(
    confirmed.keys() | corrections.keys() | context.keys()
)
assert len({(r["workbook"], r["row"]) for r in selected}) == len(selected)
with (p / "oral_arm_review.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=selected[0], lineterminator="\n")
    w.writeheader()
    w.writerows(selected)
print(len(selected), Counter(r["decision"] for r in selected))
