from context_attention_raw import fit_driver,read_head
from pathlib import Path
import json
P=Path('pg1184_ctp.json');d=json.loads(P.read_text());prov=json.loads(Path('pg1184_ctp_provenance.json').read_text())
assert d['fit_sha256']==prov['fit_sha256'] and d['checkpoint_sha256']==prov['checkpoint_sha256'] and d['exact_replay_factor_bag']
assert not Path('pg1184_atb.json').exists() and not Path('pg1184_atb.bin').exists()
avail=int(next(l.split()[1]for l in Path('/proc/meminfo').read_text().splitlines()if l.startswith('MemAvailable:')))*1024
# Actual mapped ledger, 2 x uint64 ratios, bits and bank/prep arrays.
named=d['events_bytes']+d['raw_bits']*17+d['contexts']*64
cap=avail//2-named
assert cap>0
data,z=fit_driver('pg1184_ctp.events','pg1184_fit.raw','pg1184_ctp.bin','pg1184_fit_metadata.json',299,250.02951400899474,cap)
assert len(data)==z['head_bytes'] and (not data or read_head(data) is not None)
z['ledger_sha256']=prov['events_sha256'];z['shared_cap_bytes']=299;z['table_capacity_bytes']=cap;z['scope']='FIT only, frozen CTP1, actual paid bound, no heldout'
Path('pg1184_atb.bin').write_bytes(data)
Path('pg1184_atb.json').write_text(json.dumps(z,indent=2,default=str))
print(json.dumps(z,default=str))
