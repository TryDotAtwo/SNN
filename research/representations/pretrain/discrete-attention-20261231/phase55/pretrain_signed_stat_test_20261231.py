from signed_stat_box import *
from itertools import product
from pathlib import Path
from random import Random
from time import perf_counter
from math import log2
import json,resource

def test_stats():
 # Prescribed count/likelihood fixtures only, not a sampled FIT corpus.
 A=(0,1);Y=tuple((w,len(w)<2)for k in range(3)for w in product(A,repeat=k));z=Z
 for a,b in product(Y,repeat=2):
  S=PrefixStats.observed(A,2,(a,b));z+=S.Q
 assert z==1
 docs=(( (0,0,0),False),)*5+(((0,1,0),False),)*2+(((1,0),True),)*4+(((1,1,1),False),)+(((),True),)*2
 S=PrefixStats.observed(A,3,docs)
 n=0
 for ids in ((0,0),(0,1)):
  for R0 in product((False,True),repeat=max(ids)+1):
   G,L=history_classes(S,dict(zip(A,ids)),tuple(i for i,x in enumerate(R0)if x));C=pooled_rows(S,G)
   for const in ((),(0,),(1,),(0,1),(0,2),(0,1,2)):
    U=tied_upper(S,G,const);R=tie_rows(S,G,const);assert U==prod((power(p,c)for p,c in zip(R,C)),start=O);assert all(sum(p,Z)==1 for p in R)
    assert U<=S.saturated;n+=1
 # The saturated conditional tree itself is an admissible model in
 # joint region, verifies outward prefix and conditional projections.
 def oracle(h):
  p=O
  for j,a in enumerate(h):
   C=S.C.get(h[:j])
   if C is None:return Z
   p*=F(C[S.ids[a]],sum(C))
  return p
 v,k=S.model(oracle);assert v==S.saturated
 b=0
 for l in range(4):
  for h in product(A,repeat=l):
   x,y=S.prefix_interval(h,F(1,20),16);assert x<=oracle(h)<=y;b+=1
 for h in S.hist:
  for l in range(1,4-len(h)):
   for w in product(A,repeat=l):
    x,y=S.conditional_prefix(h,w,F(1,20),16);assert x<=oracle(h+w)/oracle(h)<=y;b+=1
 return S,dict(KT_document_pairs=len(Y)**2,exact_KT_mass=str(z),tied_MLE_witnesses=n,confidence_projection_checks=b,visits=S.visits,docs=S.N)

def dual_test():
 # Arbitrary overlapping tying patterns and row normalization. Grid
 # comparator exhaustive on small denominator, no recovery bound.
 C=((5,2,1),(1,4,2),(3,1,2));E=((0,1,2),(1,3,2),(3,2,4));T=TiedDual(C,E);w,up,L=T.optimize(8,16);count=0;best=Z
 for x in product(range(7),repeat=5):
  y=tuple(F(v,6)for v in x)
  if any(sum(y[j]for j in e)!=1 for e in E):continue
  v=prod((power(tuple(y[j]for j in e),c)for e,c in zip(E,C)),start=O)
  assert v<=up;best=max(best,v);count+=1
 assert count
 # Exact interval row likelihood vs exhaustive feasible grid for
 # source-only interval constraints; no candidate precision claim.
 rng=Random(20261231);z=0
 for _ in range(48):
  A=tuple(sorted((rng.randrange(7),rng.randrange(7)))for i in range(3));P=tuple(I(F(a,6),F(b,6))for a,b in A);C0=tuple(rng.randrange(6)for i in range(3));U=row_upper(C0,P);best0=Z
  for i,j in product(range(7),repeat=2):
   q=(F(i,6),F(j,6),F(6-i-j,6))
   if any(not a.has(b)for a,b in zip(P,q)):continue
   r=power(q,C0);assert r<=U;best0=max(best0,r);z+=1
  if not sum(C0) and sum(a.lo for a in P)<=1<=sum(a.hi for a in P):assert U==1
 return dict(dual_grid=6,dual_feasible_points=count,dual_gap_bits=log2(float(up/best))if best else None,dual_log=L,waterfill_grid_comparisons=z)

def exact_prefix(B,h):
 z=B["init"];p=O;A=B["alphabet"]
 for a in h:
  i=A.index(a);p*=raw_prob(B,z)[i];z=advance(B,z,i)
 return p
def wire_test():
 w=Path("signed_hankel_rotation_model.bin").read_bytes();B=read(w);assert certified(B)
 A=B["alphabet"];d=len(B["init"]);T0=tuple(dict.fromkeys(B["ops"]));ids=tuple(T0.index(x)for x in B["ops"]);kinds=tuple(x[0]for x in T0);const=tuple(i for i,x in enumerate(B["ops"])if x[0]=="affine")
 T=Template(A,d,ids,kinds,0,const);v=T.extract(B);assert T.pack(v)==w
 # Deterministic declared raw prefix count table, not a new fit/sample.
 docs=(((A[0],A[1],A[0],A[2]),False),)*3+(((A[1],A[0],A[0],A[4]),False),)*2+(((A[2],A[0]),True),)*2+(((A[0],A[0],A[3]),True),)*2+(((),True),)
 S=PrefixStats.observed(A,4,docs);p,k=S.model(lambda h:exact_prefix(B,h));assert p==exact_law(S,w,const)
 Q=T.upper(S,tuple(ir(x)for x in v));U,L=T.structural(S);assert Q==p<=U
 X=tuple(I(x-F(1,100),x+F(1,100))for x in v);assert T.upper(S,X)>=p
 # Exact matrix interval metric obstruction on one altered coefficient.
 a=list(v);j=d;a[j]+=F(1,10);assert T.upper(S,tuple(ir(x)for x in a))==0
 # Loader's actual generalized contraction ABI: same invariant center,
 # shrink rotation by 1/2. Must not prune merely nonisometric map.
 U0=[]
 for x0 in B["ops"]:
  if x0[0]=="reset":U0.append(x0)
  else:
   M0=tuple(scale(row,F(1,2))for row in x0[1]);U0.append(("affine",M0,minus(B["center"],mv(M0,B["center"]))))
 cw=wire(dict(alphabet=A,init=B["init"],ops=tuple(U0),readout=B["readout"],G=B["G"]));CB=read(cw);cv=T.extract(CB);cp=exact_law(S,cw,const)
 assert cp is not None and cp==T.upper(S,tuple(ir(x)for x in cv))
 Ti=Template(A,d,ids,kinds,0,const,True);assert Ti.upper(S,tuple(ir(x)for x in cv))==0
 # Lawful rational retraction of arbitrary noisy signed matrices, and
 # exact no-data gauge recoding of actual frozen 70B source.
 Z0=[]
 for op in T0:
  if op[0]!="affine":continue
  Y,L0=isometric_retract(op[1],B["G"]);assert Y==op[1]
  for eps in (F(1,10),F(1,100),F(1,1000)):
   M=tuple(tuple(x+eps*(-1)**(i+j)for j,x in enumerate(r))for i,r in enumerate(op[1]));R,L1=isometric_retract(M,B["G"]);assert mm(mm(tr(R),B["G"]),R)==B["G"];Z0.append(dict(epsilon=str(eps),entry_error=str(max(abs(x-y)for a,b in zip(R,op[1])for x,y in zip(a,b))),reflections=L1.get("reflections",0)))
 R,z=gauge(B,eye(d),B["center"]);n=0
 for l in range(4):
  for h in product(A,repeat=l):assert exact_prefix(B,h)==exact_prefix(R,h);n+=1
 # Actual scalar code field restrictions from existing frozen rational
 # descriptors; brute finite field compiler correctness, no fit claim.
 V=tuple(D(x.numerator,x.numerator,x.denominator,x.denominator)for x in v);j=d+sum(d+(d*d if k=="affine"else 0)for k in kinds);x=v[j]
 # Keep actual numerator, allow every denominator representable by its
 # original physical varint byte width (not a truth denominator bound).
 D0=D(x.numerator,x.numerator,1,1<<(7*uvlen(x.denominator-1)));V=V[:j]+(D0,)+V[j+1:];inc=p/F(1<<(8*len(w)));cap=len(w)
 best=inc;raw=0
 for a,b in product(range(D0.pl,D0.ph+1),range(D0.ql,D0.qh+1)):
  if gcd(abs(a),b)!=1:continue
  vv=v[:j]+(F(a,b),)+v[j+1:];q=T.pack(vv);r=exact_law(S,q,const)
  if r is not None and len(q)<=cap:best=max(best,r/F(1<<(8*len(q))));raw+=1
 # Full rational box B&B exact within this restricted source control.
 out,hi,L2=search(T,S,inc,cap,domains=V);assert out[0]==hi==best
 cut,u,L3=search(T,S,inc,cap,domains=V,node_cap=0);assert cut[0]<=best<=u
 # Actual proposals from one fixed deterministic count fixture with
 # confidence-simple coordinates, not claimed actual training.
 op=dict(zip(A,ids));M=probe_menu(S,d);P=tuple((q,x)for probes0 in M for q,x in proposals(S,probes0,op,kinds,const=const,delta=F(1,20),bisections=8))
 assert M and P
 for q,(B0,log,simple,n0)in P:assert exact_law(S,q,const) is not None and certified(B0)
 return dict(actual_wire_bytes=len(w),actual_wire_hex=w.hex(),recenter_bytes=len(z),all_prefix_gauge_checks=n,interval_exact_projected=True,metric_exclusion=True,contraction_pass=True,strict_isometry_scope=True,reflection=Z0,finite_wire_field_domain=D0.qh,finite_wire_field_controls=raw,exact_search=L2,cutoff=L3,measured_probe_menus=len(M),lawful_proposal_sizes=tuple(len(q)for q,v in P),code_cap_from_incumbent=max_code_bytes(S.saturated,inc))

def topo_test(S):
 # Compare whole canonical small topology menu with independent actual
 # prefix structural bound enumeration at same incumbent/code budget.
 d=1;A=S.A;B,w,L=proper_candidate(A,(Z,),(("reset",(Z,)),)*len(A),((F(1,S.m),(Z,)),)*S.m,eye(1),(Z,))
 p=exact_law(S,w);inc=p/F(1<<(8*len(w)));cap=max_code_bytes(S.saturated,inc);out,u,L=topology_search(S,d,inc,cap,const_affine=True)
 wanted=[]
 for ids in ((0,0),(0,1)):
  for kinds in product(("reset","affine"),repeat=max(ids)+1):
   T=Template(A,d,ids,kinds,0,tuple(i for i,j in enumerate(ids)if kinds[j]=="affine"));U,L0=T.structural(S);B0=T.overhead+2*T.fields
   if B0<=cap and U/F(1<<(8*B0))>inc:wanted.append((ids,kinds))
 assert set((T.ids,T.kinds)for T,U in out)==set(wanted)and L["complete"]
 return dict(actual_incumbent_bytes=len(w),actual_cap=cap,complete_topology_templates=len(out),ledger=L)
def run():
 t=perf_counter();S,A=test_stats();B=dual_test();C=wire_test();D=topo_test(S)
 return dict(stats=A,dual=B,actual=C,topology=D,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
