"""Independent constructed exact controls, no corpus files."""
from raw_macro_core import *
from raw_macro_fit import *
from itertools import product
from random import Random
from fractions import Fraction as F
from collections import defaultdict
from math import prod
from time import perf_counter
import json,sys

def words(A,N):
 for n in range(N+1):
  for s in product(A,repeat=n):yield bytes(s)
def output(ops,vals,registry=DEFAULT):
 q=[]
 for o in ops:
  if o[0]=="lit":q.append(o[1])
  elif o[0]=="ref":q.append(vals[o[1]])
  else:q.append(registry[o[1]][1](*(vals[v]for v in o[2])))
 return b"".join(q)
def oracle(ops,values,registry=DEFAULT):
 M=defaultdict(F)
 for x in product(*(list(z.items())for z in values)):
  u=[a for a,p in x];p=prod(p for a,p in x);M[output(ops,u,registry)]+=p
 assert sum(M.values())==1
 return dict(M)
def geo_trunc(B,r,N):
 # Force stop at length N+1. Exactly preserves ALL raw prefix and complete
 # masses for output observations of length <=N under left-first identity,
 # independent enumeration of the resulting finite support.
 q={}
 for x in words(tuple(B),N+1):
  if x:q[x]=prod(B[y]for y in x)*(1-r)**(len(x)-1)*(r if len(x)<=N else 1)
 assert sum(q.values())==1
 return q
def renew_oracle(M,bg,g,x):
 @lru_cache(None)
 def p(h):
  if not h:return F(1)
  z=(1-g)*bg[h[0]]*p(h[1:])
  for s,w in M.items():
   if h.startswith(s):z+=g*w*p(h[len(s):])
   elif s.startswith(h):z+=g*w
  return z
 return p(x)

def controls():
 A=tuple(b"ab");B={97:F(1,3),98:F(2,3)};G=Geometric(B)
 f1={b"a":F(1,3),b"ba":F(2,3)};f2={b"b":F(1,4),b"ab":F(3,4)}
 cases=[
 ((("ref",0),("ref",1),("ref",0)),[f1,f2]),
 ((("lit",b"a"),("ref",0),("op",0,(0,)),("lit",b"b")),[f1]),
 ((("ref",0),("ref",1),("op",0,(1,)),("ref",0),("ref",1)),[f1,f2]),
 ((("ref",0),("ref",1),("ref",2)),[f1,f2,f1]),
 ((("ref",0),("ref",0),("ref",1),("ref",1)),[f1,f2])]
 C=Counter();r=F(3,5);g=F(2,7)
 for ops,vals in cases:
  m=Macro(ops,[Finite(v)for v in vals]);M=oracle(ops,vals)
  for x in words(A,6):
   comp,c=m.scan(x)
   assert c.value(r)==sum(w for a,w in M.items()if len(a)>len(x)and a.startswith(x));C["finite_prefix"]+=1
   for i in range(len(x)+1):assert comp.get(i,Poly()).value(r)==M.get(x[:i],0);C["complete_endpoints"]+=1
   z=raw_prefix([B[y]for y in x],m,x,g,r);assert z==renew_oracle(M,B,g,x);C["renewal"]+=1
 # Proper unbounded generated child law, exact finite observer to N=4.
 T=4
 for ops,_ in cases:
  n=variable_count(ops);R=geo_trunc(B,r,T);M=oracle(ops,[R]*n);m=Macro(ops,[G]*n)
  for x in words(A,T):
   a,b=m.both(x)
   assert a.value(r)==M.get(x,0)
   assert b.value(r)==sum(w for s,w in M.items()if len(s)>len(x)and s.startswith(x));C["unbounded_vs_analytic_truncation"]+=1
   if len(x)<T:
    assert m.cylinder(x).value(r)==a.value(r)+sum(m.cylinder(x+bytes([y])).value(r)for y in A);C["prefix_conservation"]+=1
 # Recursive macros, providers are proper earlier modules (acyclic library).
 inner=Macro((("ref",0),("op",0,(0,))),[Finite(f1)]);Mi=oracle(inner.ops,[f1]);outer=Macro((("ref",0),("ref",1),("ref",0)),[inner,Finite(f2)]);Mo=oracle(outer.ops,[Mi,f2])
 for x in words(A,6):
  a,b=outer.both(x);assert a.value(r)==Mo.get(x,0)and b.value(r)==sum(w for s,w in Mo.items()if len(s)>len(x)and s.startswith(x));C["nested_source"]+=1
 # Exact all-use forward/backward derivatives and gate/stop posterior stats:
 # polynomial product over latent complete/censored paths independently
 # expanded; product rule checks both derivative identities.
 for ops,_ in cases:
  m=Macro(ops,[G]*variable_count(ops));x=b"ababab";L=Lattice.compile(x,[B[y]for y in x],m)
  z,c=L.evaluate(g,r,moments=True)
  P=defaultdict(F);P[(0,0,0,0)]=1
  chart=[P]+[defaultdict(F)for _ in x]
  for i in range(len(x)):
   for (a,b,u,v),w in list(chart[i].items()):
    chart[i+1][a+1,b,u,v]+=w
    for j,Q in L.edges[i]:
     for (s,t),k in Q.c.items():chart[j][a,b+1,u+s,v+t]+=w*k
  Q=chart[-1];norm=sum(w*(1-g)**a*g**b*r**u*(1-r)**v for (a,b,u,v),w in Q.items());assert norm==z
  stat=tuple(sum(k[t]*w*(1-g)**k[0]*g**k[1]*r**k[2]*(1-r)**k[3]for k,w in Q.items())/z for t in range(4));assert stat==c;C["explicit_path_moments"]+=1
  for g0,g1,r0,r1 in [(F(1,8),F(3,4),F(1,4),F(3,4)),(g,g,r,r)]:
   U0=L.upper(g0,g1,r0,r1)
   for u in (g0,(g0+g1)/2,g1):
    for v in (r0,(r0+r1)/2,r1):assert L.evaluate(u,v)<=U0;C["rectangle"]+=1
  assert L.upper(g,g,r,r)==z
  # Baseline-old graph derivative at g=0 from true all-use positive factors.
  old=tuple(((i+1,F(1)),)for i in range(len(x)))
  new=tuple(tuple((j,p.value(r))for j,p in E)for E in L.edges)
  zz,counts,dd=union_birth(len(x),old,new,g,moments=True)
  assert zz==z and counts==c[:2];assert dd==z*(c[1]/g-c[0]/(1-g));C["union_derivative"]+=1
  zz,counts,dd=union_birth(len(x),old,new,F(0),moments=True)
  assert zz==1 and dd==L.derivative_zero(r);C["birth_direction"]+=1
 # New successor absent under baseline: derivative includes its suffix.
 old=(((1,F(1,2)),),((3,F(1,2)),),((3,F(3,4)),));new=(((2,F(1,3)),),((3,F(2,3)),),((3,F(1,4)),))
 z,c,d=union_birth(3,old,new,F(0),moments=True)
 assert z==F(1,4)and d==F(1,3)*F(3,4)-2*F(1,4)+F(1,2)*F(2,3);C["new_successor"]+=1
 # Physical codec and exact optimizer against literal finite 16-ticket scan.
 for ops,_ in cases:
  for D in (16,256):
   for r0 in(1,D):w=pack(ops,D,D-1,r0);assert unpack(w)==(ops,D,D-1,r0);C["wire_roundtrip"]+=1
 tiny=[b"abababaa",b"baabba"]
 rows=[[B[y]for y in d]for d in tiny];cand=[o for o,_ in cases[:2]]
 best=F(1);cp=b""
 for o in cand:
  for g0 in range(1,16):
   for r0 in range(1,17):
    w=pack(o,16,g0,r0)
    z=score_wire(tiny,rows,B,w)[0]/(1<<(8*len(w)))
    if z>best or z==best and (len(w),w)<(len(cp),cp):best=z;cp=w
 Z=fit(tiny,rows,B,cand,40,modes=(16,));assert Z.complete and Z.score==best and Z.best==cp;C["optimizer"]+=1
 return dict(C)

# Fixed constructed sequence family. No segmentation is passed to learner.
# Distinct arbitrary high-entropy byte strings at non-fixed latent lengths.
def construct(seed,N):
 R=Random(seed);raw=[]
 for i in range(N):
  # No literal boundary markers and unrelated noise on both sides.
  left=bytes(R.randrange(256)for _ in range(1+i%2));a=bytes(R.randrange(256)for _ in range(5+i%3));b=bytes(R.randrange(256)for _ in range(2+(i//3)%3));right=bytes(R.randrange(256)for _ in range(1+(i+1)%2))
  raw.append(left+a+b+a[::-1]+right)
 return raw

def causal_rows(raw,order=4):
 # Proper hierarchical adaptive suffix count base over ALL 256 bytes.
 # Fixed uniform prior, one pseudo-observation from shorter suffix; every
 # row updates only after observed raw. BOS distinct via shorter length.
 hist=defaultdict(Counter);out=[];past=b""
 for y in raw:
  p=F(1,256);keys=[past[-n:]if n else b""for n in range(min(order,len(past))+1)]
  for k in keys:C=hist[k];p=(C[y]+p)/(1+sum(C.values()))
  out.append(p)
  for k in keys:hist[k][y]+=1
  past+=bytes([y])
 return out

def cache_graph(raw,ps,registry=DEFAULT):
 # Uniform mass over every strictly earlier substring occurrence and each
 # preinstalled unary transform, incl identity. No latent boundary labels.
 # At no previous value, gate fallback is exactly original one byte law.
 n=len(raw);B=[F(1)]
 for p in ps:B.append(B[-1]*p)
 E=[]
 for i in range(n):
  if i==0:E.append(((1,Poly(1)),));continue
  m=defaultdict(int);N=0
  for j in range(i):
   for k in range(j+1,i+1):
    v=raw[j:k];L=[v]+[bytes(fn(v))for ar,fn in registry.values()if ar==1]
    for s in L:
     N+=1;rem=raw[i:]
     if rem.startswith(s):m[i+len(s)]+=1
     elif s.startswith(rem):m[n]+=1
  E.append(tuple((j,Poly(F(v,N)*B[i]/B[j]))for j,v in sorted(m.items())))
 return Lattice(n,tuple(E))
def fit_cache(docs,rows,D=(16,256)):
 A=[cache_graph(d,p)for d,p in zip(docs,rows)];best=F(1);arg=None;gain=F(1);wire=0;L=0
 for den in D:
  for k in range(1,den):
   L+=1;z=prod(a.evaluate(F(k,den),F(1))for a in A);w=6;q=z/(1<<(8*w))
   if q>best:best=q;arg=(den,k);gain=z;wire=w
 return best,arg,gain,wire,L

def bits(z):
 from math import log2
 z=F(z);return log2(z.numerator)-log2(z.denominator)
def summary(Fit):
 return dict(wire_hex=Fit.best.hex(),wire_bytes=len(Fit.best),syntax=repr(unpack(Fit.best))if Fit.best else None,paid_bits=bits(Fit.score),raw_bits=bits(Fit.best_raw),upper_paid_bits=bits(Fit.upper),complete=Fit.complete,work=Fit.counts)

def learning():
 raw=construct(43,8);test=construct(97,4);B={y:F(1,256)for y in range(256)};rows=[causal_rows(d)for d in raw];held=[causal_rows(d)for d in test]
 cap=16;start=perf_counter();cand,c0=syntax_support(raw,cap);c1=perf_counter()-start
 lit,l0=syntax_support(raw,cap,mode="literal")
 # Single primitive no-reuse source and all possible concatenations of
 # independent geometric variables within same physical cap. A separate
 # strongest generic reversal-aware history copy control has all donor spans.
 untied=[tuple(("ref",i)for i in range(k))for k in range(1,(cap-7)//2+1)]
 M=fit(raw,rows,B,cand,cap,time_cap=40)
 L=fit(raw,rows,B,lit,cap,time_cap=20)
 U=fit(raw,rows,B,untied,cap,time_cap=10)
 t=perf_counter();cache=fit_cache(raw,rows);cache_t=perf_counter()-t
 out=dict(scope="manufactured raw-only opaque variables; one fresh constructed control, not corpus or language quality",train_docs=len(raw),train_bytes=sum(map(len,raw)),fresh_docs=len(test),fresh_bytes=sum(map(len,test)),extension_cap=cap,proposal=dict(candidates=len(cand),stats=c0,seconds=c1,literal_candidates=len(lit),literal_stats=l0),reused=summary(M),literal=summary(L),untied=summary(U),cache=dict(paid_bits=bits(cache[0]),gate=cache[1],raw_bits=bits(cache[2]),wire_bytes=cache[3],point_evals=cache[4],seconds=cache_t))
 for (k,Ft) in [("reused",M),("literal",L),("untied",U)]:
  z,c=score_wire(raw,rows,B,Ft.best,moments=True);assert z==Ft.best_raw
  z2,_=score_wire(test,held,B,Ft.best);out[k]["fresh_raw_bits"]=bits(z2);out[k]["fresh_paid_bits"]=bits(z2)-8*len(Ft.best);out[k]["posterior_stats"]=[float(x)for x in c]
 if cache[1]:
  den,k=cache[1];z=prod(cache_graph(d,p).evaluate(F(k,den),1)for d,p in zip(test,held));out["cache"]["fresh_raw_bits"]=bits(z);out["cache"]["fresh_paid_bits"]=bits(z)-8*cache[3]
 else:out["cache"].update(fresh_raw_bits=0,fresh_paid_bits=0)
 return out
if __name__=="__main__":
 if sys.argv[1]=="control":print(json.dumps(controls(),sort_keys=True))
 elif sys.argv[1]=="learn":print(json.dumps(learning(),sort_keys=True))
