"""Paired short association comparison; preserves raw outputs and configuration."""
import csv
import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

from hetnet.compare import compare
from hetnet.config import Scenario

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=root/'validation'/'association-check')
out=parser.parse_args().output
out.mkdir(parents=True,exist_ok=False)
binary=root/'build/native/hetnet'
records=[]
for cells in (40,50):
    controls=[]
    for association in ('sinr','sbs-first'):
        cfg=Scenario(sbs=cells,ues=150,duration=10,warmup=30,wakeDelay=2,association=association,split='test')
        started=time.monotonic()
        result=compare(binary,cfg,out/f'{cells}-{association}',[12345],policies=('always-on',),workers=1)
        record=result['records'][0]
        folder=out/f'{cells}-{association}'/'always-on-seed12345'
        with (folder/'hetnet-bs-intervals.csv').open(newline='') as f:bs=list(csv.DictReader(f))
        total=sum(float(r['mean_served_active_ues']) for r in bs)
        macro=sum(float(r['mean_served_active_ues']) for r in bs if r['bs']=='0')
        with (folder/'hetnet-post-users.csv').open(newline='') as f:
            active=[r for r in csv.DictReader(f) if r['step']=='0' and float(r['demand_mbps'])>0]
        rows={k:record[k] for k in ('qos_user_time','full_demand_user_time','mean_power_w','energy_wh')}
        rows.update(sbs=cells,association=association,macro_share=macro/total if total else 0,
                    first_active=len(active),first_macro=sum(r['serving_bs']=='0' for r in active),
                    first_sbs=sum(int(r['serving_bs'])>0 for r in active),
                    first_unserved=sum(r['serving_bs']=='-1' for r in active),seconds=time.monotonic()-started)
        records.append(rows)
        controls.append((record['traffic_sha256'],record['topology_sha256'],(folder/'hetnet-schema.csv').read_bytes()))
    assert controls[0]==controls[1], 'Traffic, topology and feature schema must match across association modes'
payload={'passed':True,'scope':'Paired 10-second Always-on tests; no learned-policy or sleep-control claims',
         'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'records':records}
(out/'results.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
print(json.dumps(payload,indent=2))
