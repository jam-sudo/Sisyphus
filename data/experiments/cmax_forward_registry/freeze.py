"""Snapshot protocol-only records and the existing model pins for the fixed registry window."""

import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

p = Path(__file__).resolve().parent
query = "AREA[HealthyVolunteers]Yes AND AREA[Phase]PHASE1 AND AREA[StudyType]INTERVENTIONAL AND AREA[InterventionType]DRUG AND AREA[StudyFirstPostDate]RANGE[2026-11-01, 2026-12-02] AND (oral AND pharmacokinetics)"
params = {
    "query.term": query,
    "fields": "NCTId,BriefTitle,StudyFirstPostDate,OverallStatus,HasResults,ResultsFirstPostDate,InterventionName,InterventionDescription,ArmGroupLabel,ArmGroupDescription,PrimaryOutcomeMeasure",
    "pageSize": 100,
    "countTotal": "true",
}
url = "https://clinicaltrials.gov/api/v2/studies?"
records = []
while True:
    with urlopen(url + urlencode(params), timeout=30) as response:
        page = json.load(response)
    for row in page["studies"]:
        assert "resultsSection" not in row
        records.append(row)
    if "nextPageToken" not in page:
        break
    params["pageToken"] = page["nextPageToken"]
records.sort(key=lambda r: r["protocolSection"]["identificationModule"]["nctId"])
assert (
    len({r["protocolSection"]["identificationModule"]["nctId"] for r in records})
    == len(records)
    == page["totalCount"]
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


pins = p.parent / "cmax_native32_confirmation/pins.json"
for name, digest in json.loads(pins.read_text()).items():
    assert sha(Path(name)) == digest, name
output = dict(
    query=query,
    studies=records,
    model_pinset_sha256=sha(pins),
    protocol_sha256=sha(p / "protocol.md"),
)
with (p / "registry.json").open("x") as f:
    json.dump(output, f, indent=2, allow_nan=False)
print(len(records), sum(bool(r.get("hasResults")) for r in records))
