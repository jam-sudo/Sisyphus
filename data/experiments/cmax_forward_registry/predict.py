"""Archive pre-result forecasts at the protocol dose for the HS-10382 pilot."""
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

P = Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'cmax_native32_confirmation'))
import rehearse

study_id = 'NCT07933224'
rows = list(csv.DictReader((P/'identity_screen.csv').open()))
row = next(r for r in rows if r['name']=='HS-10382')
assert row['parent_overlap']==row['scaffold_overlap']==''
with urlopen('https://clinicaltrials.gov/api/v2/studies/'+study_id+'?fields=NCTId,OverallStatus,HasResults,ResultsFirstPostDate',timeout=20) as f:
    live = json.load(f)
status = live['protocolSection']['statusModule']
assert live['protocolSection']['identificationModule']['nctId']==study_id and not live.get('hasResults') and not status.get('resultsFirstPostDateStruct')
assert status['overallStatus']=='NOT_YET_RECRUITING'
protocol=rehearse.read(P/(study_id+'.json'))
assert '160 mg under fasting conditions' in json.dumps(protocol)
structure=rehearse.read(P/'name_lookup.json')['HS-10382'][0]
assert str(structure['CID'])==row['cid']
for path, digest in rehearse.read(rehearse.HERE/'pins.json').items():
    assert rehearse.sha(Path(path))==digest
rehearse.HERE=P
inputs=P/'rehearsal_inputs.json'
compounds=[dict(id=study_id,smiles=structure['SMILES'],arms=[dict(arm='fasted_160mg',dose_mg=160.0)])]
stage=sys.argv[1]
if stage=='features':
    if not inputs.exists():
        rehearse.write(inputs,compounds)
    assert rehearse.read(inputs)==compounds
    rehearse.structure_features(compounds)
else:
    assert rehearse.read(inputs)==compounds
    engines={'native32':rehearse.native32,'meta':rehearse.meta}
    output=engines[stage](compounds)
    assert math.isfinite(output[0]['arms'][0]['cmax_mg_l']) and output[0]['arms'][0]['cmax_mg_l']>0
    rehearse.write(P/(stage+'.json'),dict(rows=output,inputs_sha256=rehearse.sha(inputs),
        recorded_utc=datetime.now(timezone.utc).isoformat(),registry_status=status['overallStatus'],
        status='forward pilot; nominal tablet dose, release type, active-moiety basis and postdose fasting duration await corroboration'))
