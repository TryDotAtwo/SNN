"""Actual source variable-arity content type signature operation.
Complete witnessed signature chart (all raw spans), query content-type
presence or wildcard, exact conditioned raw expert and old fallback.
Standalone projected all-string type code + actual signature+rule/gate.
No source raw text published; no semantic/heldout claim.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from relative_pointer_packet import Budget
from type_pair_compatibility_training import Atlas,Frame,Cell
from raw_context_type_tree import read
from raw_context_type_projection import Codec,read_overrides
from phase466_query_boundary_relation_screen import bucket_upper
from phase462_joint_boundary_fit import jensen_upper
from causal_native_package import blob
from recovered_source_base import u
from directed_source_score import fit_rate,score
import pickle,json,time,sys,resource,math
def main(sec):
 t=time.monotonic();S,K,C=pickle.loads(Path('phase495_content_signature_chart.private.bin').read_bytes());_,P=pickle.loads(Path('phase486_content_class_packet.private.bin').read_bytes());D=pickle.loads(Path('phase484_content_type_source.private.bin').read_bytes());T=read(Path('phase485_contextual_type.cp.private.bin').read_bytes());L=pickle.loads(Path('phase488_distributional_types.private.bin').read_bytes());V=read_overrides(Path('phase488_distributional_overrides.cp.private.bin').read_bytes());codec=Codec(D['vocabulary'],T,max(L)+1,V);scale=1<<24;C0=Counter()
 def wire(q,cls,g):
  seq=K[cls[0]];cp,m=codec.projection('distributional',tuple(sorted(set(seq)|({q}if q is not None else set()))))
  return b'TSC1'+blob(cp)+u(len(seq))+b''.join(u(m[v])for v in seq)+bytes([q is not None])+(u(m[q])if q is not None else b'')+u(g.numerator)+u(g.denominator)
 def fee(q,cls):return 8*len(blob(wire(q,cls,F(1))))
 avail=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024;B=Budget(sys.maxsize,avail//8,1<<20,sec)
 with Atlas(B,24,len(P),'actual_phase495','actual_RNS6_RBC2',owner_certified=True)as A:
  for i,Z,q,H in C:
   r=P[i];cells=[]
   for j,l,h in Z:
    v=H if j==q else (F(0),F(0))
    cells.append(Cell((j,0),(F(l,S),F(h,S)),v,True))
   Q=Counter(L[x]for x in r['query_ids']);lo,hi=r['raw'];p0,p1=r['direct'];reserve=min(F(1),r['fixed'][0]/p1)
   A.add(Frame(tuple(sorted(Q.items())),tuple(cells),(lo,min(F(1),hi)),(p0,min(F(1),p1)),r['raw_weight'],reserve),owner_certified=True)
   C0['active_class_cells']+=len(cells)
  R=A.offers(fee);menu=[];best={k:dict(rule=None,rate=[0,1],paid=[0.,0.],raw=[0.,0.],fee_bits=0)for k in ('direct','relation')};U={k:F(0)for k in best}
  for o in R:
   k='direct'if o.alpha is None else'relation';C0[k+'_rows']+=1
   if o.paid_upper<=0:continue
   C0[k+'_positive_tangent']+=1;key=(o.alpha,o.beta);fee0=fee(*key);B0=[(int(l*scale),int(h*scale))for l,h in A.contrasts(key)if l or h]
   if not B0:continue
   ub=min(F(o.raw_upper,scale),jensen_upper(B0,scale,scale))
   if ub<=fee0:continue
   C0[k+'_positive_jensen']+=1;u1,_,p=bucket_upper(B0,scale,scale);ub=min(ub,u1)
   if ub<=fee0:continue
   C0[k+'_positive_bucket']+=1;menu.append((p/math.log(2)-fee0,ub-fee0,ub,fee0,k,key,tuple(B0)))
  print('actual content signature menu',dict(C0),'active',len(menu),flush=True)
  menu.sort(key=lambda x:(x[0],x[1]),reverse=True)
  for prop,bound,ub,fee0,k,key,B0 in menu:
   if time.monotonic()-t>sec:
    U[k]=max(U[k],bound);C0['deferred']+=1;continue
   if bound<=F(best[k]['paid'][0]):U[k]=max(U[k],bound);C0['dominated']+=1;continue
   X=[(1+F(l,scale),1+F(h,scale))for l,h in B0];C0['fitted']+=1
   if len(X)>1:Q=fit_rate(X,24);ub=min(ub,min(F(v[3],scale)for v in Q))
   else:Q=[(F(1,2),*score(X,F(1,2),24),0)]
   if all(l>0 for l,h in X):Q.append((F(1),*score(X,F(1),24),0))
   U[k]=max(U[k],ub-fee0)
   for g,l,h,_ in Q:
    p=wire(*key,g);f=8*len(blob(p))
    if l/scale-f>best[k]['paid'][0]:
     best[k]=dict(rule=[key[0],key[1][0]],signature_arity=len(K[key[1][0]]),rate=[g.numerator,g.denominator],raw=[l/scale,h/scale],paid=[l/scale-f,h/scale-f],fee_bits=f,active_frames=len(X),physical_cp_bytes=len(p))
     Path('phase499_'+k+'.cp.private.bin').write_bytes(p)
  O=dict(scope='actual full variable-arity content signature conditional raw expert, shared query-type presence or direct wildcard, all active source misses, exact physical projected code and all shared rate upper; no multirow or heldout',counts=dict(C0),models=best,all_single_paid_upper={k:float(u)for k,u in U.items()},strict_relation_over_direct=F(best['relation']['paid'][0])>U['direct'],seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase499_signature_type_fit.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
