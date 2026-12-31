"""Independent FIT-only bytewise consistency check of frozen MNL1 arms.
Uses first eligible natural document per source by proposal availability, not target.
Never accesses new or conditional DEV outcomes. No model fitting.
"""
import json,hashlib,math,time
from pathlib import Path
from mixed_native_lm import load_docs,split,proposals,ratios,schedule,base_arrays,mix_arrays,increments
from mixed_native_deploy import Model
from pretrain_record_objects_offer import Offer
R=json.load(open('mixed_native_result.json'));Aw=open('gsm_joint.bin','rb').read();Cw=open('gsm_compose.bin','rb').read();Ow=open('record_offer.bin','rb').read();S=Offer(Ow).delimiters;assert S==(44,10)
D=load_docs();picked={}
for src,d in D:
 if split(d)==0 or src in picked:continue
 E=proposals(d,Aw,Cw,Ow)
 if (src==0 and not any(a is not None for _,a,b in E)) or (src==1 and not any(b is not None for _,a,b in E)):continue
 picked[src]=(d,E)
 if len(picked)==3:break
assert len(picked)==3
out=[];maxerr=0;maxnorm=0.0;t=time.perf_counter()
for row in R['arms']:
 w=Path('mixed_'+row['background']+'_'+row['arm']+'.bin').read_bytes();assert len(w)==row['wire_bytes'] and hashlib.sha256(w).hexdigest()==row['wire_sha256']
 mod=Model(w)
 for src,(d,E) in sorted(picked.items()):
  mod.reset();L,M=base_arrays(d,mod.sys[0],4,S) if len(mod.sys)==1 else mix_arrays(d,mod.sys,S)
  T=schedule([(src,ratios(d,L,M,E))],(mod.a>0,mod.b>0));exp=float(L[-1]+sum(increments(T,mod.a,mod.b,mod.order)))
  z=[];norm=[];seen=set()
  for k,x in enumerate(d):
   sig='base' if mod.branch is None else tuple(b[0] for b in mod.branch)
   if sig not in seen:
    p=mod.probabilities();seen.add(sig);norm.append(abs(math.fsum(p)-1));assert all(q>=0 for q in p)
   z.append(mod.observe(x))
  actual=math.fsum(z);e=abs(actual-exp);maxerr=max(maxerr,e);nn=max(norm,default=0);maxnorm=max(maxnorm,nn);assert e<1e-7,(row['arm'],src,e)
  out.append([row['background'],row['arm'],src,len(d),len(T),e,nn,len(seen)])
print(json.dumps({'checked':len(out),'max_logp_error':maxerr,'max_norm_error':maxnorm,'rows':out,'seconds':time.perf_counter()-t},sort_keys=True))
