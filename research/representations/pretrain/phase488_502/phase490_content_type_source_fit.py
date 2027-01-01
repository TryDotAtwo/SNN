"""Actual source query-content-type→raw endpoint type-pair operation.
Complete fine chart reused by exact post-map learned tree or distributional
type assignment. New proper conditioned expert with old RBC2 raw fallback.
Full physical all-string projected content code, query presence, raw
start/end and rate; direct wildcard and raw identity controls.
No independent or semantic claim until actual free/paired tests.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from relative_pointer_packet import Budget
from type_pair_compatibility_training import Atlas,Frame,Cell
from raw_context_type_tree import read
from raw_context_type_projection import Codec,read_overrides
from phase466_query_boundary_relation_screen import bucket_upper
from phase462_joint_boundary_fit import jensen_upper
from causal_native_package import blob
from directed_source_score import fit_rate,score
import pickle,json,time,sys,resource,numpy as np
def charts():
 with Path('phase489_fine_type_chart.private.bin').open('rb')as f:
  while True:
   try:yield pickle.load(f)
   except EOFError:return
def regrid(ids,eids,Z,H,M):
 assert sum(map(int,Z[:,:,1].flat))<2**64 and sum(map(int,H[:,:,1].flat))<2**64
 if M is None:return ids,eids,Z,H
 a=np.asarray([M[k]for k in ids],dtype=int);b=np.asarray([M[k]for k in eids],dtype=int);aa,ia=np.unique(a,return_inverse=True);bb,ib=np.unique(b,return_inverse=True)
 z=np.zeros((len(aa),len(bb),2),dtype=np.uint64);h=np.zeros_like(z)
 np.add.at(z,(ia[:,None],ib[None,:]),Z);np.add.at(h,(ia[:,None],ib[None,:]),H)
 return tuple(map(int,aa)),tuple(map(int,bb)),z,h
def main(mode,sec):
 t=time.monotonic();D0=pickle.loads(Path('phase484_content_type_source.private.bin').read_bytes());S,P=pickle.loads(Path('phase486_content_class_packet.private.bin').read_bytes());assert S==1<<44;S0=1<<24
 T=read(Path('phase485_contextual_type.cp.private.bin').read_bytes());L=pickle.loads(Path('phase485_contextual_types.private.bin').read_bytes());K=max(L)+1;O=read_overrides(Path('phase488_distributional_overrides.cp.private.bin').read_bytes());L1=pickle.loads(Path('phase488_distributional_types.private.bin').read_bytes());codec=Codec(D0['vocabulary'],T,K,O)
 M=None if mode=='identity'else tuple(L if mode=='tree'else L1)+(K,K+1)
 # Complete global actual positive target-witnessed pair roster.
 witness=set();n=0
 for i,a,b,z,h in charts():
  for x,y in zip(*np.where(h[:,:,1]>0)):
   p,q=a[x],b[y];witness.add((p,q)if M is None else(M[p],M[q]))
  n+=1
 assert n==len(P)
 avail=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024;B=Budget(sys.maxsize,avail//8,1<<20,sec)
 def wire(q,b,r):return codec.wire(mode,q,*b,r)
 def fee(q,b):return 8*len(blob(wire(q,b,F(1))))
 C=Counter();results={}
 with Atlas(B,24,len(P),'actual_phase489_fine','actual_RNS6_RBC2',owner_certified=True)as A:
  for i,a,b,z,h in charts():
   a,b,z,h=regrid(a,b,z,h,M);ia={x:j for j,x in enumerate(a)};ib={x:j for j,x in enumerate(b)};cells=[]
   for p,q in witness:
    if p not in ia or q not in ib:continue
    j,k=ia[p],ib[q];zl,zh=map(int,z[j,k]);hl,hh=map(int,h[j,k])
    if not zh:assert not hh;continue
    # Actual original physical raw start support positive, all stop
    # hazards interior except known fresh and forced; positive upper
    # from checked positive scan iff at least one valid source span.
    cells.append(Cell.grid(p,q,zl,zh,hl,hh,S,support=True))
   r=P[i];Q=Counter(r['query_ids']if M is None else(M[x]for x in r['query_ids']))
   lo,hi=r['raw'];p0,p1=r['direct'];reserve=min(F(1),r['fixed'][0]/p1)
   f=Frame(tuple(sorted(Q.items())),tuple(cells),(lo,min(F(1),hi)),(p0,min(F(1),p1)),r['raw_weight'],reserve)
   A.add(f,owner_certified=True);C['rows']+=len(cells)
   if (i+1)%100==0:print(mode,'frames',i+1,'cells',C['rows'],'seconds',round(time.monotonic()-t,2),flush=True)
  R=A.offers(fee);menu=[];best={q:dict(rule=None,rate=[0,1],paid=[0.,0.],raw=[0.,0.],fee_bits=0)for q in ('direct','relation')};U={q:F(0)for q in best}
  for o in R:
   k='direct'if o.alpha is None else'relation';C[k+'_rows']+=1
   if o.paid_upper<=0:continue
   C[k+'_positive_tangent']+=1
   key=(o.alpha,o.beta);f=fee(*key);B0=[(int(l*S0),int(h*S0))for l,h in A.contrasts(key)if l or h]
   if not B0:continue
   ub=min(F(o.raw_upper,S0),jensen_upper(B0,S0,S0))
   if ub<=f:continue
   C[k+'_positive_jensen']+=1;u1,r0,proposal=bucket_upper(B0,S0,S0);ub=min(ub,u1)
   if ub<=f:continue
   C[k+'_positive_bucket']+=1;menu.append((proposal/np.log(2)-f,ub-f,ub,f,k,key,tuple(B0)))
  print(mode,'actual screens',dict(C),'active',len(menu),flush=True)
  menu.sort(key=lambda x:(x[0],x[1]),reverse=True)
  for prop,bound,u0,f,k,key,B0 in menu:
   if time.monotonic()-t>sec:
    U[k]=max(U[k],bound);C['deferred']+=1;continue
   if bound<=F(best[k]['paid'][0]):
    U[k]=max(U[k],bound);C['dominated']+=1;continue
   X=[(1+F(l,S0),1+F(h,S0))for l,h in B0];C['fitted']+=1
   if len(X)>1:
    Q=fit_rate(X,24);u0=min(u0,min(F(v[3],S0)for v in Q))
   else:Q=[(F(1,2),*score(X,F(1,2),24),0)]
   if all(l>0 for l,h in X):Q.append((F(1),*score(X,F(1),24),0))
   U[k]=max(U[k],u0-f)
   for v,l,h,_ in Q:
    p=wire(*key,v);ff=8*len(blob(p))
    if l/S0-ff>best[k]['paid'][0]:
     best[k]=dict(rule=[key[0],list(key[1])],rate=[v.numerator,v.denominator],raw=[l/S0,h/S0],paid=[l/S0-ff,h/S0-ff],fee_bits=ff,physical_cp_bytes=len(p),active_frames=len(X))
     Path('phase490_'+mode+'_'+k+'.cp.private.bin').write_bytes(p)
  F0=A.free_upper()
  R0=dict(scope='actual strongest RBC2 path content type pair mixture; complete positive-witnessed single direct/query-type selection, all active misses, exact physical projected type or identity code cost, source only.',mode=mode,counts=dict(C),target_pair_roster=len(witness),models=best,all_single_paid_upper={k:float(v)for k,v in U.items()},free_representation_raw_upper=float(F(F0['raw_upper'],F0['grid'])),strict_relation_over_direct=F(best['relation']['paid'][0])>U['direct'],seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,budget=B.receipt())
  Path('phase490_'+mode+'_content_type_fit.json').write_text(json.dumps(R0,indent=2));print(json.dumps(R0))
if __name__=='__main__':main(sys.argv[1],float(sys.argv[2]))
