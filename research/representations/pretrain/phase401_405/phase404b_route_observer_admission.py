"""Source-only broad route-subset reachability admission. Universal
minimal support signature upper for ALL shared route subsets in each
actual anchor pair; exact free raw head conditional MLE. Candidate births
are actual witnessed minimal support sets, not length/mask sweeps.
Complete actual source whole raw output likelihood and explicit code/state.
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
from big_factor_log_intervals import bounded
from collections import Counter,defaultdict
from functools import lru_cache
from fractions import Fraction as F
import pickle,json,time,sys,resource

def readpath(w):
 R=Reader(w);p=RolePath.read(R);finish(R,p.wire());return p

def logtab(n):return tuple(ticks(F(i),24) if i else (0,0) for i in range(n+1))
def main(sec):
 t=time.monotonic();I=fields();Y=tuple(x[-1]for x in I);M=len(Y);C,route=pickle.loads(Path('phase403_observer_antichain.private.bin').read_bytes());K=tuple(r for r,i in sorted(route.items(),key=lambda r:r[1]));G=Grammar.read(Path('phase389_consensus_grammar_5.private.bin').read_bytes());P=RootProvider(G);H=Hierarchy.read(Path('phase398_hro_acquisition.whole_hierarchy.private.bin').read_bytes(),P);empty=Hierarchy(P.types,(),());ids={};out_ids={x:i for i,x in enumerate(sorted(set(Y)))};B=Counter();old=[];T0=Counter()
 for i,y in enumerate(Y):p=(B[y]+F(1,1<<(9*len(y)+1)))/(i+1);old.append(p);T0[p.numerator]-=1;T0[p.denominator]+=1;B[y]+=1
 p0,p1,_=bounded(T0.items(),F(1,128));LOG=logtab(M);Q0=1<<24
 def entropy_lower(V):
  R=defaultdict(Counter)
  for v,y in zip(V,Y):R[v][y]+=1
  z=0
  for a in R.values():
   n=sum(a.values());z+=n*LOG[n][0]-sum(v*LOG[v][1]for v in a.values())
  return max(F(0),F(z,Q0)),len(R)
 @lru_cache(maxsize=None)
 def step(i,n,c):return ticks((1+F(c)/old[i])/(n+1),24)if n else(0,0)
 @lru_cache(maxsize=None)
 def score(present,positive):
  B=defaultdict(Counter);N=Counter();l=h=0;V=[]
  for i,y in enumerate(Y):
   x=None if not present>>i&1 else int(bool(positive>>i&1));V.append(x);a,b=step(i,N[x],B[x][y]);l+=a;h+=b;N[x]+=1;B[x][y]+=1
  return l,h,tuple(V)
 def cp(k,mask):
  r=tuple(K[i]for i in range(len(K))if mask>>i&1);A=[]
  for j,t,p in k:A.append(Projection(t,(readpath(p),)))
  for j,t,a,b in r:A.append(Projection(t,(readpath(a),readpath(b))))
  h=project_writer(P,H,A);return b'RCL1'+blob(h.wire())+encode(k)+u(len(r))+b''.join(encode(x)for x in r),h
 # For adaptive old+observed-count rows, pure static entropy bound is
 # not valid. Safe per-event arbitrary coarsening/old rate upper: the
 # actual feature class must contain its own universal signature class.
 # Grant ANY union of prior whole signature classes separately at each
 # event, AND any positive old-reserve rate. Max prior empirical ratio
 # via complete fractionally ordered optional groups, or old P itself.
 @lru_cache(maxsize=None)
 def upstep(i,a,b):return ticks(max(F(1),F(a,b)/old[i]) if b else F(1),24)[1]
 def adaptive_upper(V):
  D=defaultdict(Counter);N=Counter();hi=0
  for i,(v,y)in enumerate(zip(V,Y)):
   a=D[v][y];b=N[v]
   Q=sorted(((D[k][y],n)for k,n in N.items()if k!=v and n),key=lambda q:F(q[0],q[1]),reverse=True)
   for h,n in Q:
    if b and h*b<=a*n:break
    a+=h;b+=n
   hi+=upstep(i,a,b);D[v][y]+=1;N[v]+=1
  return F(hi,Q0)
 best=None;all_upper=[];closed=0;open0=0;rawmax=None;offers=0;paidmax=0;seen=0;reason=None;support_union=set();Umax=None;Smax=None;staticclosed=0;point_fee_pruned=0
 for k,col in C.items():
  if time.monotonic()-t>sec:reason='declared source wall offer';break
  V=tuple(col.get(i)for i in range(M));h0,n=entropy_lower(V);U=p1-h0;minfee=8*(4+len(blob(empty.wire()))+len(encode(k))+len(u(1))+min(len(encode(r))for r in K));staticU=U-minfee;staticclosed+=staticU<=0
  if Smax is None or staticU>Smax[0]:Smax=(staticU,float(U),n,minfee)
  U=adaptive_upper(V);paidU=U-minfee;all_upper.append(dict(adaptive_raw_upper=float(U),min_initial_fee_bits=minfee,adaptive_paid_upper=float(paidU),state_classes=n));seen+=1
  if seen%50==0:print('pairs',seen,'all-rate closed',closed,'offers',offers,'seconds',round(time.monotonic()-t,2),flush=True)
  if Umax is None or paidU>Umax[0]:Umax=(paidU,float(U),n,minfee)
  if paidU<=0:closed+=1;continue
  open0+=1;B={};present=0
  for i,a in col.items():
   present|=1<<i
   for x in a:B[x]=B.get(x,0)|(1<<i)
  support_union.update(B)
  # All actual minimal proof masks (not all unions). Complete bitset
  # witness support for each candidate, arbitrary path length.
  for m in B:
   z=0
   for s,b in B.items():
    if s&m==s:z|=b
   l,h,V=score(present,z);offers+=1
   minimum=8*(4+len(blob(empty.wire()))+len(encode(k))+len(u(m.bit_count()))+sum(len(encode(K[i]))for i in range(len(K))if m>>i&1))
   if F(h,Q0)<=minimum:
    point_fee_pruned+=1
    if rawmax is None or l>rawmax[0]:rawmax=(l,dict(raw_gain=[l/Q0,h/Q0],min_code_bits=minimum,positive_events=z.bit_count(),present_events=present.bit_count(),selected_routes=m.bit_count()))
    continue
   W,writer=cp(k,m);state=state_wire(V,Y,ids,out_ids);fee=8*(len(W)+len(state));pay=F(l,Q0)-fee;paidmax+=pay>0
   a=dict(raw_gain=[l/Q0,h/Q0],paid=[float(pay),h/Q0-fee],cp_bytes=len(W),state_bytes=len(state),selected_routes=m.bit_count(),writer_lenses=len(writer.lenses),positive_events=z.bit_count(),present_events=present.bit_count(),states=len(set(V)))
   if rawmax is None or l>rawmax[0]:rawmax=(l,a)
   key=(pay,-fee,W)
   if best is None or key>best[0]:best=(key,a,W,state,k,m)
 R=dict(scope='actual source arbitrary route-subset AND shared positive old/count ticket upper: grant per-event arbitrary coarsening of complete prior universal signature classes and free local rates; pure static head entropy separately scoped; actual minimal witness births fixed unit only; new representations/learned arbitrary renderer not excluded',frames=M,anchor_pairs=len(C),processed_pairs=seen,complete=seen==len(C),reason=reason,all_subsets_excluded_pairs=closed,all_subsets_open_pairs=open0,max_free_paid_upper=float(Umax[0]),max_free_raw_upper=Umax[1],max_partition_classes=Umax[2],max_upper_min_fee=Umax[3],pure_static_head_excluded_pairs=staticclosed,max_pure_static_paid_upper=float(Smax[0]),max_pure_static_raw_upper=Smax[1],point_fee_pruned=point_fee_pruned,source_old_NLL_bits=[float(p0),float(p1)],unique_support_masks=len(support_union),minimal_offer_count=offers,positive_paid_minimal=paidmax,raw_best=rawmax[1]if rawmax else None,paid_best=best[1]if best else None,score_cache=score.cache_info()._asdict(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase404b_route_observer_admission.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
 if best:Path('phase404b_route_observer.cp.private.bin').write_bytes(best[2]);Path('phase404b_route_observer.state.private.bin').write_bytes(best[3]);Path('phase404b_route_observer.selection.private.bin').write_bytes(pickle.dumps((best[4],best[5]),protocol=5))
if __name__=='__main__':main(float(sys.argv[1]))
