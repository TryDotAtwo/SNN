"""Verification only of the last immutable accepted TRAIN checkpoint."""
from pathlib import Path
from pcfg_protocol import pairs
from nominal_grammar import read,wire
from nominal_slice import mobile_candidates,Orbit
from synchronous_macro import tok
from nominal_fast_fit import atomic
import json,hashlib,time,resource
src=Path('pcfg_official_train.src');tgt=Path('pcfg_official_train.tgt');d=Path('pcfg_recovered_fit')
t=time.perf_counter();sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(src.read_bytes())=='db9225a725e907b786df5a51c2f966b82ac92d1c2983fd82bb07b1a693dd6e63'
assert sha(tgt.read_bytes())=='604b73127083b9dc6f6331be6722423d2344eac36278e48d658618f0e78a8da9'
P=pairs(src,tgt);v,T,I=tok(P);O=Orbit(len(v),mobile_candidates(list(T.items())));D=O.dictionary(list(T.items()));assert D is not None
j=json.loads((d/'progress.json').read_text());b=(d/j['checkpoint_file']).read_bytes();assert sha(b)==j['checkpoint_sha256']
vv,G=read(b);assert vv==v and G.O.mobile==O.mobile and G.copy
assert all(G.canonical(x)==y for x,y in D.items())
assert all(G.decode(x)==y for x,y in T.items())
assert wire(v,G.O,G.L,G.R,G.copy)==b
for name in ('raw','orbit','orbit_copy'):
 w,H=read((d/(name+'.ngp')).read_bytes());assert w==v
 if name=='raw':assert H.L==T and not H.R
 elif name=='orbit':assert H.L==D and not H.R
 else:assert all(H.canonical(x)==y for x,y in D.items()) and not H.R
assert len(b)<(d/'orbit_copy.ngp').stat().st_size and len(G.R)>0
atomic(d/'nominal.ngp',b)
q=dict(**j,finalization='verification-only after user/runtime interruption; no further fit, no heldout accessed',raw_rows=len(P),all_unique_raw_exact=len(T),all_canonical_exact=len(D),final_verification_seconds=time.perf_counter()-t,peak_final_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,train_src_sha256=sha(src.read_bytes()),train_tgt_sha256=sha(tgt.read_bytes()),model_sha256=sha(b),baseline_sha256={n:sha((d/(n+'.ngp')).read_bytes())for n in ('raw','orbit','orbit_copy','copy_only')})
atomic(d/'fit.json',json.dumps(q,indent=2).encode());print(json.dumps(q),flush=True)
