"""Price and round-trip the actual Phase295 fixed uniform finite ECP1 bank.
Directed numerical source gain was measured independently by phase295.
No claim of full online runtime or transfer here.
"""
from pathlib import Path
import json
from fractions import Fraction as F
from causal_evidence_training import Model,Machine
def run():
 d=json.loads(Path('phase295_natural_group_point.json').read_text());base=Path('phase192_natural_local_local.private.bin').read_bytes();m=Machine.previous(None,reset=True,phase=False);M=Model(base,m,tuple(map(F,d['rates'])),tuple(d['tickets']));p=M.wire();assert Model.read(p)==M;C=M.control();q=C.wire();assert Model.read(q)==C
 fee=8*(len(p)-len(base));f0=8*(len(q)-len(base));out=dict(scope='actual Phase295 same causal group persistent finite prior ECP1 portable initial CP canonical decode, two-part source fee; no full runtime replay',cp_bytes=len(p),fee_bits=fee,context_free_cp_bytes=len(q),context_free_fee_bits=f0,paid_bits=[v-fee for v in d['persistent_group_raw_bits']],control_paid_bits=[v-f0 for v in d['context_free_same_bank_raw_bits']],exact_roundtrip=True)
 Path('phase295_natural_group_point.private.bin').write_bytes(p);Path('phase295_natural_group_control.private.bin').write_bytes(q);Path('phase295_natural_group_portable.json').write_text(json.dumps(out,indent=2));return out
if __name__=='__main__':print(json.dumps(run()))
