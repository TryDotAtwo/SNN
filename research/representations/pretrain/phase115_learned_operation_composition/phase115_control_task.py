"""Constructed raw-operation acquisition benchmark, independent from natural NLL.
Learner gets raw source docs and offsets only. Hidden permutation and test
outputs are evaluator-only. Structural cases selected before model scores."""
from pathlib import Path
import json,hashlib,time
from collections import defaultdict
from phase89_smoothing import cpread
def sha(x):return hashlib.sha256(x).hexdigest()
def packet(docs):
 raw=bytearray();off=[0]
 for x in docs:raw.extend(x);off.append(len(raw))
 return bytes(raw),off
def prepare():
 t=time.monotonic();base=Path('phase96_smoothed_selected.bin').read_bytes();_,rows=cpread(base);words={w for w in rows if w};prefixes={w[:i]for w in words for i in range(len(w)+1)};D=max(map(len,words));allchars=set().union(*(set(w)for w in words));sync=next((bytes([c])for c in range(256)if c not in allchars),None)
 if sync is None:raise ValueError('general synchronizer search needed')
 def state(h):return next((h[-d:]if d else b''for d in range(min(D,len(h)),-1,-1)if (h[-d:]if d else b'')in prefixes),b'')
 def donor(h):
    key=state(h);j=next((j for j in range(len(h)-1,-1,-1)if state(h[:j])==key),None)
    if j is None:return b''
    return max((v for v in words if h[j:].startswith(v)),key=len,default=b'')
 primitives=sorted(w[0]for w in words if len(w)==1);assert len(primitives)>1
 # Hidden opaque derangement, derived from fixed pre-existing base hash,
 # not model score or heldout. The learner does not receive this table.
 order=sorted(primitives,key=lambda a:hashlib.sha256(base[:32]+bytes([a])).digest())
 T={a:order[(i+1)%len(order)]for i,a in enumerate(order)};assert all(a!=b for a,b in T.items())
 transform=lambda w:bytes(T[a]for a in w)
 evalkey=min(w for w in words if len(w)==D)
 # Atomic source only, different public context keys from the eval key.
 # Fixed byte budget is inherited from the existing source calibration workload.
 source=[];source_bytes=0;covered=set();keys_used=0;limit=248996
 for c in sorted((w for w in words if w!=evalkey),key=lambda w:(-len(w),w)):
    used=False
    for a in primitives:
        w=bytes([a]);h=sync+c+w+sync+c
        if state(h)!=c or donor(h)!=w:continue
        x=h+transform(w)
        if source_bytes+len(x)>limit:break
        source.append(x);source_bytes+=len(x);covered.add(a);used=True
    keys_used+=used
    if source_bytes+len(sync)*2+2*len(c)+2>limit:break
 assert source and covered
 H,off=packet(source);Path('phase115_control_train.raw').write_bytes(H)
 meta={'scope':'Constructed raw atomic demonstrations only, source learner receives bytes/offsets; hidden derivation table not in metadata; no natural quality claim','bytes':len(H),'docs':len(source),'offsets':off,'sha':sha(H),'base_sha':sha(base),'source_keys_used':keys_used,'covered_symbols':len(covered),'source_byte_cap':limit}
 Path('phase115_control_train_meta.json').write_text(json.dumps(meta,indent=2))
 # Heldout input-only: longer actual selected dictionary words use only
 # source-covered primitives, no atomic donor repeats. Structural eval key
 # reserved. Select largest equal-length target-absent group, no scores.
 groups=defaultdict(dict)
 for w in sorted(words):
    if len(w)<=1 or not set(w)<=covered:continue
    h=sync+evalkey+w+sync+evalkey;y=transform(w)
    if state(h)!=evalkey or donor(h)!=w or y in h:continue
    groups[len(w)].setdefault(w,h)
 if not groups:raise ValueError('no heldout compositional metadata')
 length,g=min(groups.items(),key=lambda kv:(-len(kv[1]),kv[0]))
 held=sorted(g.items());hist=[h for w,h in held];R,ro=packet(hist);Path('phase115_control_eval_inputs.raw').write_bytes(R)
 hmeta={'scope':'Input-only heldout unseen composite donors; same full AC key, actual causal provider donor verified, transformed target absent from own prompt by preregistered evaluator rule; outputs not delivered to learner','bytes':len(R),'docs':len(hist),'offsets':ro,'sha':sha(R),'target_length':length,'source_atomic_only':True,'same_full_state':True,'distinct_donors':len(held),'candidate_groups':{str(k):len(v)for k,v in groups.items()},'source_sha':sha(H)}
 Path('phase115_control_eval_inputs_meta.json').write_text(json.dumps(hmeta,indent=2))
 # Evaluator-only oracle: do not load from learner source runner. Freeze its
 # hash and generate actual heldout target bytes only after learned CP.
 oracle={'map':{str(k):v for k,v in T.items()},'target_donors':[w.hex()for w,h in held],'source_sha':sha(H),'eval_input_sha':sha(R)}
 Path('phase115_control_oracle.json').write_text(json.dumps(oracle,separators=(',',':')))
 pre={'scope':'Controlled composition prereg, atomic raw demonstrations vs unseen longer donors; source, eval input, hidden oracle hash frozen before learning; no model-score selection. Same complete FNG state. Strong raw task parser/table compiler and copy controls.','source':{k:v for k,v in meta.items()if k!='offsets'},'eval':{k:v for k,v in hmeta.items()if k!='offsets'},'oracle_sha':sha(Path('phase115_control_oracle.json').read_bytes()),'generator_sha':sha(Path('phase115_control_task.py').read_bytes()),'frozen_unix':time.time(),'seconds':time.monotonic()-t}
 Path('phase115_control_prereg.json').write_text(json.dumps(pre,indent=2));print(pre)
if __name__=='__main__':prepare()
