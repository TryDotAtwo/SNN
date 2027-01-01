"""Frame-local causal content type fragment predictor, no persistent
literal dictionary. Reuse actual old joint fragment likelihood boxes
from Phase491 GLOBAL unigram source ratio: D_local/B = (D_local/D_global)
(D_global/B), and global unseen implies local unseen; no old raw replay.
Same strict reserve and actual observed causal writes.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from raw_context_type_tree import read,type_of
from raw_context_type_projection import read_overrides
from phase429_natural_raw_ppm import fields
from causal_native_package import Reader
import pickle,json,time,resource
def main():
 t=time.monotonic();R=pickle.loads(Path('phase491_context_type_ratios.private.bin').read_bytes());G=R['unigram'];T=read(Path('phase485_contextual_type.cp.private.bin').read_bytes());OV=read_overrides(Path('phase488_distributional_overrides.cp.private.bin').read_bytes())
 p=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert p.raw(4)==b'RSB1';d=p.uint()
 modes=tuple(R);out={k:[]for k in modes};global_c=Counter();gN=0;C=Counter();idx=0
 def typ(w,k):return OV.get(w,type_of(T,w))if k else type_of(T,w)
 for c,q,y in fields():
  U=Counter();PR=defaultdict(Counter);PT=[defaultdict(Counter),defaultdict(Counter)];TT=[defaultdict(Counter),defaultdict(Counter)];E=[defaultdict(Counter),defaultdict(Counter)];N=[Counter(),Counter()];prev=None;local=0;W=c.split(bytes([d]))
  for i,w in enumerate(W):
   v=(w,256 if i==len(W)-1 else d);old=G[idx];idx+=1
   Dg=F(global_c[v],gN)if gN else None;uni=F(U[v],local)if local else None
   q=PR[prev];D={'unigram':uni,'raw_prev':F(q[v],sum(q.values()))if q else uni}
   for k,m in enumerate(('tree','distributional')):
    a=typ(w,k);b=None if prev is None else typ(prev[0],k);q=PT[k][b];r=TT[k][b]
    D[m+'_prev']=F(r[v],sum(r.values()))if r else uni
    D[m+'_factor']=F(q[a],sum(q.values()))*F(E[k][a][v],N[k][a])if q and N[k][a]else F(0)if q else uni
   for key,z in D.items():
    if z is None:r=(F(1),F(1))
    elif not z:r=(F(0),F(0))
    else:
     assert Dg is not None and Dg>0;r=(old[0]*z/Dg,old[1]*z/Dg)
    out[key].append(r);C[key+'_positive']+=r[1]>0
   global_c[v]+=1;gN+=1;U[v]+=1;local+=1;PR[prev][v]+=1
   for k in range(2):
    a=typ(w,k);b=None if prev is None else typ(prev[0],k);PT[k][b][a]+=1;TT[k][b][v]+=1;E[k][a][v]+=1;N[k][a]+=1
   prev=v
 assert idx==len(G);Path('phase497_local_context_type_ratios.private.bin').write_bytes(pickle.dumps(out,protocol=5))
 R=dict(scope='complete actual source frame-local proper fragment predictor ratios derived from actual old global unigram source boxes, same full raw context law and old shadow. No persistent dictionary; local scratch state only.',fragment_events=idx,counts=dict(C),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase497_local_context_type_ratios.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
