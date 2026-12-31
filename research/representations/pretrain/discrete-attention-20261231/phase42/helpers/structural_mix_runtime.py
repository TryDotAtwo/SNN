"""Exact structural Bayesian mixture on one/shared causal count partition.

Portable PDA BAS1/PDA1 modules with common raw CGM. No duplicate count
history per hypothesis within a selected shared group. Full-law exact
integer readout or directed bounded posterior with exact histogram fallback.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict,OrderedDict
from functools import lru_cache
from math import lcm,gcd
from pathlib import Path
from time import perf_counter
import struct,sys,json
import shared_decode as C
from predictive_dfa_deploy import parse_module
from bayes_structure_share import reachable,library_unpack
from structural_mix_store import Store,all_layouts,bits
from expert_dyadic import Arithmetic,Box,D,Limit,intersection,compare_positive
from expert_runs import range_key,exact_key,key_size,paired_block
U=1<<64

def projective(v):
 v=tuple(map(F,v));d=lcm(*(x.denominator for x in v));a=[int(x*d)for x in v];g=gcd(*a)
 if g<=0 or min(a)<=0:raise ValueError("positive architecture weights")
 return tuple(x//g for x in a)
def prior_code(modules):
 b=[8*len(m)for m in modules];M=max(b)
 return projective([1<<(M-x)for x in b])
def addlog(dst,src):
 for k,v in src.items():
  if k.startswith("largest_")or k.startswith("max_"):dst[k]=max(dst[k],v)
  else:dst[k]+=v

def compile_shared(base,modules,H,*,storage="auto",memory_cap=None,max_reads=None,max_key_probes=None):
 t=perf_counter();modules=tuple(modules);r,G=C.parse(base);ac,bs=C.compile_ac(r,G);K=len(ac["go"])+1
 z=[parse_module(m,K)for m in modules];e=[a for a,f in z];fs=[f for a,f in z];S=tuple(map(len,fs))
 V,R=reachable(ac,fs);ledger={};p=all_layouts(V,K,S,256,H,max_key_probes=max_key_probes,storage=storage,memory_cap=memory_cap,max_reads=max_reads,ledger=ledger)
 return dict(base=base,modules=modules,H=H,ac=ac,base_stats=bs,K=K,e=e,f=fs,S=S,reach=R,plans=p,seconds=perf_counter()-t,
  **ledger)

class Shared:
 def __init__(self,base,modules,H,*,prior=None,layout=None,storage="auto",memory_cap=None,max_reads=None,max_key_probes=None,
              mode="exact",mantissa_bits=64,max_working_bits=None,max_exact_bits=None,max_rebuild_bitwork=None,base_cache_bytes=None,prepared=None,query_cache_cells=None):
  if H<0 or mode not in("exact","bounded")or(mantissa_bits<2)or(max_working_bits is not None and max_working_bits<mantissa_bits):raise ValueError("config")
  if query_cache_cells is not None and query_cache_cells<0:raise ValueError("query cache cap")
  cc=compile_shared(base,modules,H,storage=storage,memory_cap=memory_cap,max_reads=max_reads,max_key_probes=max_key_probes)if prepared is None else prepared
  if cc["base"]!=base or cc["modules"]!=tuple(modules)or cc["H"]!=H:raise ValueError("compiled input mismatch")
  self.base=base;self.modules=tuple(modules);self.ac=cc["ac"];self.base_stats=cc["base_stats"];self.K=cc["K"];self.e=cc["e"];self.f=cc["f"];self.S=cc["S"];self.reach=cc["reach"]
  self.J=len(modules);self.A=256;self.H=H
  plans=cc["plans"];self.compile_metadata=cc["all_candidate_metadata"];self.plan_menu=[p[0]for p in plans]
  plans=[(z,gs)for z,gs in plans if (memory_cap is None or z["logical_cap_bytes"]<=memory_cap)and(max_reads is None or z["worst_distinct_row_reads"]<=max_reads)and(max_key_probes is None or all(g.index.probe_limit<=max_key_probes for g in gs))and(storage=="auto"or all(k==storage for k in z["storage"]))]
  if layout is not None:
   k=tuple(tuple(g)for g in layout);plans=[a for a in plans if tuple(tuple(g)for g in a[0]["groups"])==k]
  if not plans:raise MemoryError("no admissible count layout under declared caps")
  p,gs=min(plans,key=lambda z:(z[0]["logical_cap_bytes"],z[0]["worst_distinct_row_reads"],z[0]["row_updates_per_raw"]))
  self.plan=p;self.store=Store(gs,p["storage"],256,H);self.compile_sec=cc["seconds"] if prepared is None else 0
  self.prior=prior_code(modules)if prior is None else projective(prior)
  if len(self.prior)!=self.J:raise ValueError("prior")
  self.q=self.K-1;self.s=[0]*self.J;self.t=0;self.mode=mode;self.p=mantissa_bits
  self.max_working_bits=max_working_bits;self.max_exact_bits=max_exact_bits;self.max_rebuild_bitwork=max_rebuild_bitwork
  A=Arithmetic(self.p);self.W=self.prior if mode=="exact"else None
  self.box=tuple(A.exact(F(w,self.prior[0]))for w in self.prior)if mode=="bounded"else None
  self.log=Counter();self.cache=None;self.row_cache={};self.query_cache_cap=query_cache_cells;self.bb=OrderedDict();self.base_cache_cap=base_cache_bytes;self.base_cache_used=0;self.factor_cache=None
  self.max_W_bits=max(x.bit_length()for x in self.prior);self.max_working_W_bits=0
  if self.base_cache_cap is not None and self.base_cache_cap<0:raise ValueError("base cache cap")
 @classmethod
 def from_cp(cls,cp,H,**kw):
  if cp[:4]!=b"IAC1":raise ValueError("tag")
  n=struct.unpack_from("<I",cp,4)[0]
  return cls(cp[8:8+n],library_unpack(cp[8+n:]),H,**kw)
 def base_key(self,q):
  return self.K if q==self.K-1 else int(self.ac["out"][q])
 def ticks(self,q):
  return self.ac["bos"]if q==self.K-1 else self.ac["oq"][self.ac["out"][q]]
 def cache_get(self,k):
  if k in self.bb:self.bb.move_to_end(k);self.log["base_cache_hit"]+=1;return self.bb[k][0]
  return None
 def cache_put(self,k,v,n):
  if self.base_cache_cap is not None and n>self.base_cache_cap:return
  if k in self.bb:self.base_cache_used-=self.bb.pop(k)[1]
  while self.base_cache_cap is not None and self.base_cache_used+n>self.base_cache_cap:
   _,(_,m)=self.bb.popitem(last=False);self.base_cache_used-=m;self.log["base_cache_evict"]+=1
  self.bb[k]=(v,n);self.base_cache_used+=n
 def B(self,q=None,keep=True):
  q=self.q if q is None else q;k=("full",self.base_key(q));z=self.cache_get(k)
  if z is None:
   z=tuple(C.numerators(bytes(self.ticks(q))));self.log["base_full_products"]+=2*(self.A-1)
   if keep:self.cache_put(k,z,8*self.A)
  return z
 def B_scalar(self,q,y):
  v=self.cache_get(("full",self.base_key(q)))
  if v is not None:return v[y]
  Q=self.ticks(q);p=1
  for i,b in C.PATH[y]:z=int(Q[i]);p*=z if b else 256-z
  self.log["base_scalar_products"]+=8;return p
 def base_symbols(self,q,ys):
  ys=tuple(ys)
  # Literal complete tree product count vs selected byte paths.
  if len(ys)*8>=2*(self.A-1):
   B=self.B(q);return {y:B[y]for y in ys}
  return {y:self.B_scalar(q,y)for y in ys}
 def top_outside(self,q,S):
  k=("rank",self.base_key(q));z=self.cache_get(k)
  if z is None:
   B=self.B(q,keep=False);z=bytes(sorted(range(self.A),key=lambda y:(-B[y],y)));self.cache_put(k,z,self.A)
   self.log["base_rank_build"]+=1
  return next(y for y in z if y not in S)
 def head(self,N):
  # actual alpha=2^e dyadic. Return integer a,k,d per head, shared 2^64.
  out=[]
  for i,n in enumerate(N):
   e=self.e[i][self.q];a=1<<max(0,e);k=1<<max(0,-e);out.append((a,k,a+k*n))
  return tuple(out)
 def atoms(self):
  if self.cache is None:
   n,A=self.store.full_atoms(self.q,self.s,self.row_cache,self.query_cache_cap);self.cache=(n,A);self.row_cache.clear();self.log["atom_cache_build"]+=1
  else:self.log["atom_cache_hit"]+=1
  return self.cache
 def scalar_counts(self,y):
  if self.cache is None:return self.store.scalar(self.q,self.s,y,self.row_cache)
  N,A=self.cache;v=[0]*self.J
  for m,C0 in A.items():
   c=C0.get(y,0)
   for h in bits(m):v[h]+=c
  self.log["scalar_atom_reuse"]+=1;return N,tuple(v)
 def hist_ranges(self):
  """Complete per-member exact prior evidence from shared counts, no raw
  tape and no persistent duplicate marginal rows. Work charged in per-q
  temporary arrays and signed factor range records."""
  if self.factor_cache is not None:return self.factor_cache
  out=[[]for _ in range(self.J)]
  for q,C0 in self.store.marginals():
   self.log["rebuild_q"]+=1
   self.log["max_marginal_scratch_cells"]=max(self.log["max_marginal_scratch_cells"],sum(len(c)for c in C0.values()))
   B=self.base_symbols(q,{y for z in C0.values()for y in z})
   for (h,s),c in C0.items():
    n=sum(c.values())
    if not n:continue
    alpha=F(2)**self.e[h][q]
    out[h].append((alpha,n,-1))
    for y,m in c.items():out[h].append((alpha*F(B[y],U),m,1))
  # Every history contributes exactly t numerator increments and t denom
  # increments per model; no chronology required for these fixed heads.
  if any(sum(n for a,n,s in R if s>0)!=self.t or sum(n for a,n,s in R if s<0)!=self.t for R in out):raise AssertionError("hist evidence")
  keys=tuple(range_key(R+[(a,n,-s)for a,n,s in out[0]])for R in out)
  self.log["range_records"]+=sum(map(len,out));self.log["cancelled_range_segments"]+=sum(map(len,keys))
  self.factor_cache=(tuple(tuple(R)for R in out),keys);return self.factor_cache
 def exact_weights(self):
  if self.mode=="exact":return self.W
  R,keys=self.hist_ranges();bounds=[key_size(k)for k in keys]
  den=sum(b+self.prior[0].bit_length()for a,b,n in bounds);num=max(a+w.bit_length()for (a,b,n),w in zip(bounds,self.prior))
  size=sum(sum(key_size(k)[:2])for k in set(keys))+self.J*(den+num)+sum(x.bit_length()for x in self.prior)
  self.log["exact_key_bits_bound"]=max(self.log["exact_key_bits_bound"],size)
  if self.max_exact_bits is not None and size>self.max_exact_bits:raise MemoryError("exact odds expansion beyond declared limb bound")
  memo={};v=[]
  for i,k in enumerate(keys):
   if k not in memo:memo[k]=exact_key(k)
   v.append(memo[k]*F(self.prior[i],self.prior[0]))
  w=projective(v);self.log["exact_rebuild"]+=1;self.max_working_W_bits=max(self.max_working_W_bits,max(x.bit_length()for x in w));return w
 def evidence(self):
  R,_=self.hist_ranges();v=tuple(exact_key(range_key(A))for A in R)
  w=[F(x,sum(self.prior))*y for x,y in zip(self.prior,v)]
  return v,sum(w)
 def probs_scalar(self,y):
  N,c=self.scalar_counts(y);z=self.head(N);b=self.B_scalar(self.q,y)
  return tuple(F(a*b+k*x*U,d*U)for (a,k,d),x in zip(z,c))
 def prob(self,y):
  w=self.exact_weights();v=self.probs_scalar(y)
  return sum(x*p for x,p in zip(w,v))/sum(w)
 def prob_box(self,y):
  if self.mode=="exact":return F(self.prob(y))
  A=Arithmetic(self.p);v=self.probs_scalar(y);x=A.sum(A.mul(b,A.exact(p))for b,p in zip(self.box,v));z=A.div(x,A.sum(self.box));addlog(self.log,A.log);return z
 def readout(self,w=None):
  """Exact sparse common-denominator unnormalized integer law.
  No h-specific full marginal vectors. Shared atoms from fine row counts.
  """
  if w is None:w=self.exact_weights()
  N,G=self.atoms();z=self.head(N);D0=lcm(*(d for a,k,d in z))
  L=[U*x*k*(D0//d)for x,(a,k,d)in zip(w,z)]
  A=sum(x*a*(D0//d)for x,(a,k,d)in zip(w,z));R=Counter()
  for m,C0 in G.items():
   d=sum(L[h]for h in bits(m))
   for y,c in C0.items():
    if c:R[y]+=d*c;self.log["sparse_contrib"]+=1
  den=U*D0*sum(w)
  if A*U+sum(R.values())!=den:raise AssertionError("exact law")
  return A,R,den
 def law(self):
  a,r,d=self.readout();b=self.B();return tuple(a*x+r.get(y,0)for y,x in enumerate(b)),d
 def candidates(self,G):
  s={y for C0 in G.values()for y,c in C0.items()if c}
  if len(s)<self.A:s.add(self.top_outside(self.q,s))
  return tuple(sorted(s))
 def dominant(self,w=None):
  # Necessary cheap test: a head margin cannot exceed 1. Avoid a doomed
  # probe when even its entire mass cannot dominate rival mass.
  if w is not None:
   h=max(range(self.J),key=w.__getitem__);rest=sum(w)-w[h]
   if w[h]<=rest:return None
  else:
   A=Arithmetic(self.p);h=max(range(self.J),key=lambda i:self.box[i].lo)
   rest=A.sum(self.box[i]for i in range(self.J)if i!=h)
   if self.box[h].lo<=rest.hi:addlog(self.log,A.log);return None
  n,c=self.store.member_full(h,self.q,self.s,self.row_cache,self.query_cache_cap)
  e=self.e[h][self.q];a=1<<max(0,e);k=1<<max(0,-e);d=(a+k*n)*U
  # Head's best and runner must lie in observed support or two best
  # static base bytes outside it; exact smallest-ID ties.
  S=set(c)
  for j in range(min(2,self.A-len(S))):S.add(self.top_outside(self.q,S))
  B=self.base_symbols(self.q,S);z={y:a*B[y]+k*c.get(y,0)*U for y in S}
  y=max(S,key=lambda y:(z[y],-y));v=max((p for j,p in z.items()if j!=y),default=0);gap=z[y]-v
  self.log["dominant_candidates"]+=len(S)
  if w is not None:
   ok=w[h]*gap>rest*d
  else:
   ok=A.mul(self.box[h],A.exact(F(gap,d))).lo>rest.hi;addlog(self.log,A.log)
  self.log["dominant_attempts"]+=1
  if ok:self.log["dominant_cert"]+=1;return y
  return None
 def exact_greedy(self,w=None):
  if w is None:w=self.exact_weights()
  y=self.dominant(w)
  if y is not None:return y
  a,r,d=self.readout(w);s=set(r)
  if len(s)<self.A:s.add(self.top_outside(self.q,s))
  self.log["greedy_candidates"]+=len(s)
  B=self.base_symbols(self.q,s);return max(s,key=lambda y:(a*B[y]+r.get(y,0),-y))
 def cand_vectors(self):
  N,G=self.atoms();Z=self.head(N);ss=self.candidates(G);B=self.base_symbols(self.q,ss);V={}
  for y in ss:
   c=[0]*self.J
   for m,C0 in G.items():
    x=C0.get(y,0)
    if x:
     for h in bits(m):c[h]+=x
   V[y]=tuple(F(a*B[y]+k*x*U,d*U)for (a,k,d),x in zip(Z,c))
  self.log["greedy_candidates"]+=len(ss);return V
 def certify(self,V,box,A):
  def positive(c):return A.sum(A.mul(b,A.exact(x))for b,x in zip(box,c)if x>0)
  y=max(V,key=lambda y:(positive(V[y]).lo,-y))
  for z in V:
   if z==y:continue
   p=[a-b for a,b in zip(V[y],V[z])];l=positive(p);r=positive([-x for x in p])
   if l.lo>r.hi or y<z and l.lo>=r.hi:continue
   return None
  return y
 def bounded_rebuild(self,p,cap):
  A=Arithmetic(p,cap);_,keys=self.hist_ranges();memo={};Z=[]
  try:
   for i,key in enumerate(keys):
    if key not in memo:
     a=A.one
     # Exact positive enclosure after signed progression cancellation.
     # Rebuild all retained factors at p bits, no hidden exact odds shadow.
     for f,k,n,m in key:
      b=A.product(A.exact(f+k+j)for j in range(n));b=A.power(b,abs(m))
      a=A.mul(a,b)if m>0 else A.div(a,b)
     memo[key]=a
    z=A.mul(memo[key],A.exact(F(self.prior[i],self.prior[0])))
    Z.append(intersection(z,A.cast(self.box[i])))
   self.log["bounded_rebuild_success"]+=1
  except Limit:Z=None;self.log["bounded_rebuild_refuse"]+=1
  addlog(self.log,A.log);return Z,A.log["bitwork"]
 def greedy(self):
  if self.mode=="exact":return self.exact_greedy(),"exact"
  y=self.dominant()
  if y is not None:return y,"dominant_cert"
  V=self.cand_vectors();A=Arithmetic(self.p);z=self.certify(V,self.box,A);addlog(self.log,A.log)
  if z is not None:self.log["bounded_cert"]+=1;return z,"bounded"
  _,keys=self.hist_ranges();sizes=[key_size(k)for k in set(keys)];bit=max((a+b for a,b,n in sizes),default=2)
  # Precision doubling only while narrower than exact expansion bound;
  # explicit working bits/bitwork limit can refuse, never false ranking.
  p=self.p*2;spent=0
  while p<bit and(self.max_working_bits is None or p<=self.max_working_bits):
   cap=None if self.max_rebuild_bitwork is None else self.max_rebuild_bitwork-spent
   if cap is not None and cap<=0:break
   B,w=self.bounded_rebuild(p,cap);spent+=w
   if B is None:break
   A=Arithmetic(p);y=self.certify(V,B,A);addlog(self.log,A.log)
   # Keep only admitted persistent width, intersect previous bounds.
   K=Arithmetic(self.p);self.box=tuple(intersection(x,K.cast(b))for x,b in zip(self.box,B))
   if y is not None:self.log["refined_cert"]+=1;return y,"refined"
   p*=2
  w=self.exact_weights();A=Arithmetic(self.p)
  self.box=tuple(intersection(b,A.exact(F(x,w[0])))for x,b in zip(w,self.box))
  return self.exact_greedy(w),"hist_exact"
 def observe(self,y):
  if not 0<=y<self.A or self.t>=self.H:raise ValueError("horizon/symbol")
  N,c=self.scalar_counts(y);Z=self.head(N);B=self.B_scalar(self.q,y)
  P=tuple((a*B+k*x*U,d)for (a,k,d),x in zip(Z,c))
  if self.mode=="exact":
   D0=lcm(*(d for p,d in P));a=[w*p*(D0//d)for w,(p,d)in zip(self.W,P)];g=gcd(*a);a=tuple(x//g for x in a)
   self.max_W_bits=max(self.max_W_bits,max(x.bit_length()for x in a));self.W=a
  else:
   A=Arithmetic(self.p);p,d=P[0]
   self.box=tuple(A.one if i==0 else A.mul(self.box[i],A.exact(F(x*d,k*p)))for i,(x,k)in enumerate(P))
   addlog(self.log,A.log)
  self.store.observe(self.q,self.s,y);self.q=int(self.ac["go"][self.ac["root"]if self.q==self.K-1 else self.q,y])
  self.s=[f[s][y]for f,s in zip(self.f,self.s)];self.t+=1;self.cache=None;self.row_cache.clear();self.factor_cache=None
 def footprint(self):
  z=self.store.footprint();z.update(mode=self.mode,observed=self.t,max_exact_persistent_weight_bits=self.max_W_bits if self.mode=="exact"else 0,
   exact_persistent_weight_payload=sum((x.bit_length()+7)//8 for x in self.W)if self.W is not None else 0,
   bounded_persistent_payload_bits=sum(b.lo.m.bit_length()+b.hi.m.bit_length()+abs(b.lo.e).bit_length()+abs(b.hi.e).bit_length()+2 for b in self.box)if self.box is not None else 0,
   max_working_weight_bits=self.max_working_W_bits,log=dict(self.log),base_cache_entries=len(self.bb),base_cache_logical_bytes=self.base_cache_used)
  return z
