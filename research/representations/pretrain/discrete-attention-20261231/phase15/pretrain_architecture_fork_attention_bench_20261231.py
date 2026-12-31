"""Reproduce from result JSON, FWA1 decoder and the four sibling fork_attention modules.
Optional --raw files must be exact pinned training samples (SHA check). No network needed
for compiling programs, validating independent replay or proving serial comparison.
"""
import argparse,json,base64,hashlib
from pathlib import Path
from pretrain_architecture_finite_actions_codec_20261231 import Model
from pretrain_architecture_fork_attention_20261231 import audit
from pretrain_architecture_fork_attention_address_20261231 import compile_forks
from pretrain_architecture_fork_attention_address_codec_20261231 import read_wire,audit_wire
from pretrain_architecture_fork_attention_serial_20261231 import serial
def main():
    p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('--raw-shakespeare');p.add_argument('--raw-wiki');u=p.parse_args()
    p0=json.loads(Path(u.results).read_text());out={}
    for n in ('Shakespeare','Wiki'):
        model=base64.b64decode(p0['base_fwa1'][n]);assert hashlib.sha256(model).hexdigest()==p0['raw'][n]['cp_sha']
        z=Model(model);wire=base64.b64decode(p0['compiled'][n]['cp']);q=compile_forks(z.f,z.e,cap=p0['compiled'][n]['raw_horizon'])
        # FP tie breaks or BLAS differences may yield a different valid proposal; published certificates verified independently below.
        v=audit_wire(z.f,z.e,wire);w=serial(z.f,z.e,read_wire(wire));assert [t['status'] for t in w['rows']]==[t['status'] for t in p0['serial'][n]['rows']]
        out[n]=dict(original_wire_verified=v,recompiled_sha=q['sha'],serial=w)
        f=u.raw_shakespeare if n=='Shakespeare' else u.raw_wiki
        if f:
            b=Path(f).read_bytes();assert hashlib.sha256(b).hexdigest()==p0['raw'][n]['raw_sha']
            out[n]['stream']=audit(z.f,z.e,b)
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
