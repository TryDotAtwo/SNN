"""Actual all-length joint alias+relation subset admission on fresh TRAIN.
Same explicit prior structural state d, raw whole-field positive head;
refined graph state (d,z) against exact learned direct head B_d. Complete
prior universal support coarsening upper for all selected nonempty alias
subsets and all positive old/count rates, fixed count update. Actual
witness support births only, matched no-alias and event-local split.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields,encode,state_wire,blob
from raw_typed_grammar import Grammar
from hierarchical_role_lens import RootProvider,Hierarchy
from hierarchical_relation_provider import Path as RolePath,Projection
from hierarchical_relation_acquire import project_writer
from causal_native_package import Reader,finish
from recovered_source_base import u
from directed_source_score import ticks
from collections import Counter,defaultdict
from functools import lru_cache
from fractions import Fraction as F
import pickle,json,time,sys,resource

def readpath(w):
 R=Reader(w);p=RolePath.read(R);finish(R,p.wire());return p

def main(sec):
 t=time.monotonic();I=fields();Y=tuple(f[-1]for f in I);M=len(Y);C,S,route,D=pickle.loads(Path('phase409_alias_joint_geometry.private.bin').read_bytes());assert len(D)==M;K=tuple(r for r,i in sorted(route.items(),key=lambda q:q[1]));T=pickle.loads(Path('phase407_lossless_alias_proposal.private.bin').read_bytes());G=Grammar.read(Path('phase389_consensus_grammar_5.private.bin').read_bytes());P=RootProvider(G);H=Hierarchy.read(Path('phase398_hro_acquisition.whole_hierarchy.private.bin').read_bytes(),P);empty=Hierarchy(P.types,(),());aliasmask=sum(1<<i for i,r in enumerate(K)if r[0]==1);ids={v:i for i,v in enumerate(sorted(set(D),key=encode))};DS=tuple(ids[v]for v in D);outids={x:i for i,x in enumerate(sorted(set(Y)))};G0=Counter();R=defaultdict(Counter);N=Counter();B=[];base_gain=[0,0];SCALE=1<<24
 for i,(d,y)in enumerate(zip(DS,Y)):
  old=(G0[y]+F(1,1<<(9*len(y)+1)))/(i+1);b=(old+R[d][y])/(N[d]+1);a,h=ticks(b/old,24);base_gain[0]+=a;base_gain[1]+=h;B.append(b);G0[y]+=1;N[d]+=1;R[d][y]+=1
 # Actual graph comparison conditional on exactly SAME direct head.
 @lru_cache(maxsize=None)
 def st(i,n,c):return ticks((1+F(c)/B[i])/(n+1),24)if n else(0,0)
 @lru_cache(maxsize=None)
 def up(i,a,b):return ticks(max(F(1),F(a,b)/B[i])if b else F(1),24)[1]
 @lru_cache(maxsize=None)
 def score(p,z):
  R=defaultdict(Counter);N=Counter();a=b=0
  for i,(d,y)in enumerate(zip(DS,Y)):
   x=(d,None if not p>>i&1 else int(bool(z>>i&1)));l,h=st(i,N[x],R[x][y]);a+=l;b+=h;N[x]+=1;R[x][y]+=1
  return a,b
 def universal(col):
  G=defaultdict(Counter);N=defaultdict(Counter);a=0
  for i,(d,y)in enumerate(zip(DS,Y)):
   v=col.get(i);h=G[d,v][y];n=N[d][v]
   Q=sorted(((G[d,w][y],k)for w,k in N[d].items()if w!=v and k),key=lambda x:F(x[0],x[1]),reverse=True)
   for c,k in Q:
    if n and c*n<=h*k:break
    h+=c;n+=k
   a+=up(i,h,n);G[d,v][y]+=1;N[d][v]+=1
  return F(a,SCALE)
 def routewire(r):
  if r[0]==0:return encode(r)
  a,b=T[r[1]];return encode(r)+blob(a)+blob(b)
 RW=tuple(routewire(x)for x in K);min_alias=min(len(RW[i])for i in range(len(K))if aliasmask>>i&1)
 def wire(k,m):
  A=[]
  for j,t,p in k:A.append(Projection(t,(readpath(p),)))
  R=[]
  for i,r in enumerate(K):
   if not m>>i&1:continue
   if r[0]==0:_,j,t,p,q=r;A.append(Projection(t,(readpath(p),readpath(q))))
   else:_,(j,t,p,ns)=r;A.append(Projection(t,(readpath(p),)))
   R.append(RW[i])
  h=project_writer(P,H,A);return b'JAR1'+blob(h.wire())+encode(k)+u(len(R))+b''.join(R)
 def bits(col):
  p=0;Q={}
  for i,A in col.items():
   p|=1<<i
   for m in A:Q[m]=Q.get(m,0)|(1<<i)
  return p,Q
 def apply(Q,m):
  z=0
  for x,p in Q.items():
   if x&m==x:z|=p
  return z
 stats=Counter();maxupper=None;best=None;rawbest=None;reason=None
 for k,col in C.items():
  if time.monotonic()-t>sec:reason='declared time';break
  stats['pairs']+=1;U=universal(col);fee0=8*(4+len(blob(empty.wire()))+len(encode(k))+len(u(1))+min_alias);v=U-fee0
  if maxupper is None or v>maxupper[0]:maxupper=(v,float(U),fee0)
  if v<=0:stats['all_rate_closed']+=1;continue
  stats['open']+=1;p,A=bits(col);sp,B0=bits(S[k]);assert p==sp
  for m in A:
   if not m&aliasmask:continue
   stats['actual_alias_witness_offers']+=1;z=apply(A,m);lo,hi=score(p,z);fee=8*(4+len(blob(empty.wire()))+len(encode(k))+len(u(m.bit_count()))+sum(len(RW[i])for i in range(len(K))if m>>i&1));q=dict(raw_gain=[lo/SCALE,hi/SCALE],min_code_bits=fee,positive=z.bit_count(),present=p.bit_count(),aliases=(m&aliasmask).bit_count(),routes=(m&~aliasmask).bit_count())
   if rawbest is None or lo>rawbest[0]:rawbest=(lo,q,k,m,p,z,A,B0)
   if F(hi,SCALE)<=fee:stats['point_fee_pruned']+=1;continue
   cp=wire(k,m);V=tuple((d,None if not p>>i&1 else int(bool(z>>i&1)))for i,d in enumerate(DS));state=state_wire(V,Y,{},outids);pay=F(lo,SCALE)-8*(len(cp)+len(state));q.update(cp_bytes=len(cp),state_bytes=len(state),paid=[float(pay),hi/SCALE-8*(len(cp)+len(state))]);stats['positive_paid']+=pay>0
   if best is None or pay>best[0]:best=(pay,q,cp,state,k,m,p,z,A,B0)
  if stats['pairs']%50==0:print('pairs',stats['pairs'],'closed',stats['all_rate_closed'],'offers',stats['actual_alias_witness_offers'],'seconds',round(time.monotonic()-t,2),flush=True)
 def controls(r,paid=False):
  if r is None:return None
  if paid:_,q,cp,state,k,m,p,z,A,B0=r
  else:_,q,k,m,p,z,A,B0=r
  a,b=score(p,apply(A,m&~aliasmask));l,h=score(p,apply(B0,m));q['same_selected_no_alias_raw']=[a/SCALE,b/SCALE];q['event_private_split_raw']=[l/SCALE,h/SCALE];return q
 R0=dict(scope='actual all-length alias+relation support and adaptive coarsening bound relative same causal direct shape head, nonempty active alias-dependency subsets fixed code/head/update, actual witnessed fixed unit point only, no new representations ruled out',frames=M,pairs=len(C),processed=stats['pairs'],complete=stats['pairs']==len(C)and not reason,reason=reason,stats=dict(stats),direct_shape_classes=len(ids),direct_shape_raw_gain_vs_global=[v/SCALE for v in base_gain],max_paid_upper=float(maxupper[0]),associated_raw_upper=maxupper[1],associated_min_fee=maxupper[2],raw_best=controls(rawbest),paid_best=controls(best,True),score_cache=score.cache_info()._asdict(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase410_joint_alias_admission.json').write_text(json.dumps(R0,indent=2));print(json.dumps(R0))
 if best:Path('phase410_joint_alias.cp.private.bin').write_bytes(best[2]);Path('phase410_joint_alias.state.private.bin').write_bytes(best[3])
if __name__=='__main__':main(float(sys.argv[1]))
