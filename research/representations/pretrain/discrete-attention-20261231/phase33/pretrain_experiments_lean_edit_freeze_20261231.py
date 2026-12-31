"""Freeze final three CP hashes and certify paid FIT comparisons; no reserve access."""
import json,struct,time
from pathlib import Path
import edit_fit as E
import source_gate as S
R=E.ROOT
st=time.perf_counter();arms=[];scores=[];raws=[]
for name,p in [('raw_full','raw_base/base.bin'),('joint_global','joint_retrieval/model.bin'),('joint_tree','joint_gated_source/model.bin')]:
 cp=(R/p).read_bytes()
 if cp[:4]==b'LER1':
  a,b=struct.unpack_from('<II',cp,4);base=cp[12:12+a];provider=cp[12+a:];assert len(provider)==b
  fit=S.Fit(E.Data(base),provider);cur=fit.score(fit.t);assert cur['cp']==cp
  q=cur['score'];r=cur['raw']
 else:
  d=E.Data(cp);r=d.rawscore;q=E.priced(r,len(cp))
 arms.append(dict(name=name,path=p,wire=len(cp),sha256=E.sha(cp),fit_raw=r.bits(),fit_paid=q.bits()))
 scores.append(q);raws.append(r)
cmp={}
for i in range(3):
 for j in range(i):
  k=arms[i]['name']+'_vs_'+arms[j]['name'];cmp[k]=dict(paid_sign=E.Q.cmp(scores[i],scores[j]),raw_sign=E.Q.cmp(raws[i],raws[j]))
assert cmp['joint_tree_vs_joint_global']['paid_sign']>0
freeze=dict(cap=262144,greedy_rows=26,greedy_cap=2476,arms=arms,joint_tree_fit_paid=arms[2]['fit_paid'],joint_global_fit_paid=arms[1]['fit_paid'],exact_fit_comparisons=cmp,certificate_wall=time.perf_counter()-st)
with(R/'diagnostic_freeze.json').open('x')as f:f.write(json.dumps(freeze))
print(json.dumps(freeze))

