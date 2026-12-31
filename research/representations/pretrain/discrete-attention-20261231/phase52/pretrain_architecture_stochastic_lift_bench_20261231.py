from pretrain_architecture_stochastic_lift_20261231 import *

from pathlib import Path
import time,json,hashlib,zlib,lzma
src=Path('/tmp/asta_latent.Om1PpGui/latent.bin').read_bytes()
st=time.perf_counter();rank=rank_witness(src)
rows,stores,trials=menu(src,256)
a=[]
for row in rows:
    cp,g=materialize(src,stores,row);zz=zlib.compress(cp,9)
    a.append((len(zz),row))
print('menu',len(rows),'merge_trials',trials,'walls',time.perf_counter()-st,flush=True)
sel={}
for bits in (4,3,2,1,0):
    m=1<<bits
    state=min((v for v in a if v[1][2]<=m),key=lambda v:(v[1][1],v[0],v[1][0]))
    code=min((v for v in a if v[0]<=state[0]),key=lambda v:(v[1][1],v[0]))
    print('select',bits,state,code,flush=True)
    sel['state'+str(bits)]=state
    sel['code'+str(bits)]=code
# Exact same-law zlib control, compressed selected checkpoint also zlib.
ref=ExactReference(src,256)
results={};binary={}
for name,(zbytes,row) in sel.items():
    key=(zbytes,row)
    if key in binary:results[name]=binary[key];continue
    cp,g=materialize(src,stores,row);c=ref.certificate(cp,g);z=zlib.compress(cp,9);assert zlib.decompress(z)==cp
    assert Factor(cp).n==row[2]
    val=dict(wire=len(cp),zlib=len(z),sha256=hashlib.sha256(cp).hexdigest(),group=g,widths=row[3],states=row[2],estimated_path_kl=row[1],
      certificate={k:(list(map(str,v)) if isinstance(v,tuple) else str(v)) for k,v in c.items()},
      path_kl=tuple(map(float,c['path_kl_interval'])),worst_per_byte=float(c['d_per_byte']),initial_ratio=float(c['c_initial']))
    print('cert',name,{k:v for k,v in val.items() if k not in ('certificate','group')},flush=True)
    binary[key]=val;results[name]=val
    # Save exact CP for artifact delivery, not raw data.
    val['cp_hex']=cp.hex()
cp,g=materialize(src,stores,sel['state4'][1]);t=time.perf_counter()
pc=paired_certificate(ref,cp,g)
print('paired', {k:(list(map(float,v)) if isinstance(v,(tuple,list)) else v) for k,v in pc.items()},'wall',time.perf_counter()-t,flush=True)
out=dict(rank=rank,merge_trials=trials,menu_rows=len(rows),original_wire=len(src),original_zlib=len(zlib.compress(src,9)),original_sha=hashlib.sha256(src).hexdigest(),
  selected=results,pair={k:(list(map(str,v)) if isinstance(v,(tuple,list)) else str(v)) for k,v in pc.items()},total_wall=time.perf_counter()-st)
print('RESULT:'+json.dumps(out),flush=True)
