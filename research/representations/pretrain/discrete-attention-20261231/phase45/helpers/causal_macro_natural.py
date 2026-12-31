"""Same-base causal native macro, exact bounded length law and sparse
eligible-site renewal. Source-only until prereg audit. NumPy match compiler
has no collision hashing; all inference paths positive.
"""
from raw_macro_fit import uv,unuv,opwire,variable_count
from raw_macro_core import DEFAULT
from expert_dyadic import Arithmetic,Box,D as Dyadic
import numpy as np
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import log2,isfinite
from time import perf_counter
from pathlib import Path
import heapq,sys,json,struct,resource

def skeletons(cap=8,registry=DEFAULT):
 # Complete canonical no-literal syntax with some reused variable/operation.
 out=[]
 def go(ops,k,c,reuse):
  if reuse:out.append(ops)
  A=[(("ref",v),max(k,v+1),reuse or v<k)for v in range(k+1)]
  for oid,(arity,fn)in sorted(registry.items()):
   if arity<=0:raise ValueError("positive-arity installed op")
   for args in product(range(k),repeat=arity):A.append((("op",oid,args),k,True))
  for o,n,r in A:
   p=c+len(opwire(o))
   if p<=cap:go(ops+(o,),n,p,r)
 go((),0,0,False)
 return sorted(out,key=lambda o:(sum(map(lambda z:len(opwire(z)),o)),b"".join(map(opwire,o))))
def pack(o,M,suf,g):
 if not 1<=g<256 or M<1 or not o:raise ValueError("wire")
 return b"CMG1"+bytes([g])+uv(M)+uv(len(suf))+suf+uv(len(o))+b"".join(map(opwire,o))
def unpack(x):
 if x[:4]!=b"CMG1"or len(x)<8:raise ValueError("tag")
 g=x[4];M,p=unuv(x,5);n,p=unuv(x,p);s=x[p:p+n];p+=n
 n,p=unuv(x,p);o=[];k=0;reuse=False
 for _ in range(n):
  if p>=len(x):raise ValueError("truncated")
  q=x[p];p+=1;v,p=unuv(x,p)
  if q==1:
   if v>k:raise ValueError("binding order")
   reuse|=v<k;k=max(k,v+1);o.append(("ref",v))
  elif q==2:
   a,p=unuv(x,p);z=[]
   for _ in range(a):w,p=unuv(x,p);z.append(w)
   if v not in DEFAULT or a!=DEFAULT[v][0]or any(w>=k for w in z):raise ValueError("unknown/unbound op")
   o.append(("op",v,tuple(z)));reuse=True
  else:raise ValueError("no literal")
 if p!=len(x)or not reuse or pack(o,M,s,g)!=x:raise ValueError("wire canonical")
 return tuple(o),M,s,g

def ppmcp(cp):
 if len(cp)!=9 or cp[:4]!=b"PPM1":raise ValueError("base checkpoint")
 return struct.unpack("<BI",cp[4:])
def ppm_scalar(raw,order,slots):
 """Exact all-use PPM-C no-drop law, matching actual arena when the
 worst-case count of allocation records fits. Dict storage is reference only.
 Current y used solely to score, all updates after scoring."""
 if slots<2+(3*order+1)*len(raw):raise ValueError("arena could drop, need original physical executor")
 rows={};P=[];dsp=[];n=len(raw);log=Counter()
 for t,y in enumerate(raw):
  keys=[raw[t-k:t]for k in range(min(order,t)+1)];excluded=set();a=b=1;found=False
  for k in reversed(keys):
   C=rows.get(k)
   if not C:continue
   nn=dd=0;yy=0
   for z,c in C.items():
    if z not in excluded:
     nn+=c;dd+=1
     if z==y:yy=c
   if not dd:continue
   av=256-len(excluded);den=nn+(0 if dd==av else dd)
   if yy:a*=yy;b*=den;found=True;break
   if dd==av:raise AssertionError("excluded observed")
   a*=dd;b*=den;excluded.update(C)
  if not found:
   if y in excluded or len(excluded)>=256:raise AssertionError("PPM escape")
   b*=256-len(excluded)
  if not 0<a<=b:raise ValueError("positive PPM")
  P.append((a,b));dsp.append(log2(b)-log2(a))
  for k in keys:
   C=rows.get(k)
   if C is None:C=rows[k]={}
   C[y]=C.get(y,0)+1
 log["contexts"]=len(rows);log["distinct_context_symbols"]=sum(map(len,rows.values()))
 log["reference_records"]=2+2*(len(rows)-1)+sum(map(len,rows.values()))
 if log["reference_records"]>slots:raise AssertionError("arena")
 return P,np.array(dsp,dtype=np.float64),dict(log)

class Index:
 """Exact length-L substring equality across raw and reversal using
 canonical dyadic block IDs. No probabilistic hashes."""
 def __init__(self,raw):
  x=np.frombuffer(raw,dtype=np.uint8).astype(np.uint32);self.n=len(x);self.F=[x];self.R=[x[::-1].copy()];self.log=Counter()
 def need(self,L):
  k=L.bit_length()-1
  while len(self.F)<=k:
   j=len(self.F)-1;m=1<<j;X=[]
   for v in (self.F[-1],self.R[-1]):X.append((v[:-m].astype(np.uint64)<<32)|v[m:].astype(np.uint64))
   z=np.concatenate(X);u,inv=np.unique(z,return_inverse=True)
   if len(u)>=1<<32:raise OverflowError("ID width")
   n=len(X[0]);self.F.append(inv[:n].astype(np.uint32));self.R.append(inv[n:].astype(np.uint32));self.log["interned_pairs"]+=len(z)
  return k
 def equal(self,src,dst,L,valid,rev=False):
  k=self.need(L);w=1<<k;h=L-w
  a=self.F[k];b=self.R[k]if rev else a
  def src_slice(z):
   if not rev:return b[src+z:src+z+valid]
   hi=self.n-src-L+z+1;return b[hi-valid:hi][::-1]
  x=(src_slice(0)==a[dst:dst+valid]);self.log["compared_starts"]+=valid
  if h:x&=(src_slice(h)==a[dst+h:dst+h+valid]);self.log["compared_starts"]+=valid
  return x
 def payload(self):return sum(x.nbytes for x in self.F+self.R)

def layout(o,L):
 bind={};p=0;det=[]
 for x in o:
  if x[0]=="ref":
   v=x[1];l=L[v]
   if v in bind:det.append((bind[v],p,l,False))
   else:bind[v]=p
  else:
   if x[1]!=0 or len(x[2])!=1:raise ValueError("compiler installed unary reverse only")
   v=x[2][0];l=L[v];det.append((bind[v],p,l,True))
  p+=l
 return p,det

def starts(idx,total,det):
 n=idx.n-total+1
 if n<=0:return np.empty(0,dtype=np.int32)
 m=None
 for a,b,l,r in det:
  z=idx.equal(a,b,l,n,r);m=z if m is None else m&z
  if not np.any(m):break
 if m is None:raise ValueError("no deterministic operation")
 return np.nonzero(m)[0].astype(np.int32)

def partial(raw,i,total,det):
 """For length assignment total>remaining, check every observed
 deterministic prefix. First source identity is fully observed before
 its dependent output, so no unresolved byte assignment."""
 n=len(raw)
 if i+total<=n:raise ValueError("not censor")
 spans=[]
 for a,b,l,rev in det:
  if i+b>=n:break
  z=min(l,n-i-b);v=raw[i+a:i+a+l]
  if len(v)!=l:raise AssertionError("first identity")
  if rev:v=v[::-1]
  if raw[i+b:i+b+z]!=v[:z]:return None
  spans.append((i+b,i+b+z))
 return spans

def gatekeys(raw,order):
 n=len(raw);X=np.frombuffer(raw,dtype=np.uint8).astype(np.uint64);P=[];x=np.zeros(n,dtype=np.uint64)
 for d in range(1,order+1):
  x[d:]+=X[:n-d]<<(8*(d-1))
  y,inv,cnt=np.unique(x[d:],return_inverse=True,return_counts=True);A=np.full(n,-1,dtype=np.int32);A[d:]=inv.astype(np.int32)
  P.append((A,y,cnt))
 return P

def proposal(raw,dsp,order,*,time_cap=90,cap=8):
 N=len(raw);log=Counter();t=perf_counter();idx=Index(raw);P=np.concatenate(([0.],np.cumsum(dsp)));G=gatekeys(raw,order)
 O=skeletons(cap);L=[np.full(N,-np.inf)for _ in O];done=[0]*len(O);best=[None,None]
 gate=np.array([1]+list(range(16,256,16)),dtype=np.int64)
 def consider(k,o,M,suf,g,score,hit):
  v=dict(ops=o,M=M,suffix=suf,gate=int(g),surrogate=float(score),hit_sites=int(hit),wire_bytes=len(pack(o,M,suf,int(g))))
  b=best[k]
  if b is None or (v["surrogate"],-v["wire_bytes"],pack(o,M,suf,int(g)))>(b["surrogate"],-b["wire_bytes"],pack(b["ops"],b["M"],b["suffix"],b["gate"])):best[k]=v
 expired=lambda:perf_counter()-t>=time_cap
 M=1
 while not expired():
  for oi,o in enumerate(O):
   k=variable_count(o);v=L[oi];complete=True
   # Every tuple with max=M, exactly once; no repeat of prior length layers.
   for q in product(range(1,M+1),repeat=k):
    if max(q)!=M:continue
    if expired():complete=False;break
    total,det=layout(o,q);s=starts(idx,total,det);log["length_tuples"]+=1;log["full_occurrences"]+=len(s)
    if len(s):
     a=np.zeros(len(s),dtype=np.float64)
     for u,d,l,r in det:a+=P[s+d+l]-P[s+d]
     v[s]=np.logaddexp2(v[s],a)
   if not complete:break
   done[oi]=M;log["completed_shape_layers"]+=1
   h=np.flatnonzero(np.isfinite(v));z=v[h]-k*log2(M)
   for g0 in gate:
    g=g0/256;b=log2(1-g);y=np.logaddexp2(b,log2(g)+z)-b
    score=N*b+float(y.sum())-8*len(pack(o,M,b"",int(g0)));consider(0,o,M,b"",g0,score,len(h))
    for d,(A,K,C)in enumerate(G,1):
     m=h>=d
     val=C*b+np.bincount(A[h[m]],weights=y[m],minlength=len(K))
     val=val-8*len(pack(o,M,bytes(d),int(g0)))
     if len(val):
      j=int(np.argmax(val));suf=int(K[j]).to_bytes(d,"big")
      # key packs newest byte in low bits, big-endian gives exact suffix.
      consider(1,o,M,suf,g0,float(val[j]),int(np.sum(A[h[m]]==j)))
   if expired():complete=False;break
  if not complete:break
  M+=1
 # Last incomplete layer not considered for that shape; all retained
 # proposals came from complete length cubes for their own syntax.
 return best,dict(log,seconds=perf_counter()-t,shapes=len(O),completed_M_by_shape=[(repr(o),m)for o,m in zip(O,done)],index_payload=idx.payload(),proposal_log_arrays=sum(x.nbytes for x in L),index_log=dict(idx.log)),idx

def eligible(raw,suf):
 if not suf:return np.arange(len(raw),dtype=np.int64)
 # Exact all suffix trigger occurrences; first byte eligible at i=len(suf).
 return np.array([i for i in range(len(suf),len(raw))if raw[i-len(suf):i]==suf],dtype=np.int64)

def compile_events(raw,P,o,M,suf,idx,A,time_cap=60):
 t=perf_counter();n=len(raw);E=eligible(raw,suf);rank=np.full(n,-1,dtype=np.int64);rank[E]=np.arange(len(E));k=variable_count(o);m=len(E);out={};L=Counter();d0=M**k
 def edge(i,j,spans):
  a=1;b=d0
  for s,e in spans:
   for p in range(s,e):u,v=P[p];a*=v;b*=u;L["inverse_factors"]+=1
  a=A.exact(F(a,b));l=int(rank[i]);r=int(np.searchsorted(E,j,side="left"))
  if not 0<=l<r<=m:raise AssertionError("eligible rank")
  key=(l,r);out[key]=A.add(out[key],a)if key in out else a;L["raw_events"]+=1
 def expired():return perf_counter()-t>=time_cap
 for q in product(range(1,M+1),repeat=k):
  if expired():return None,m,dict(L,seconds=perf_counter()-t,refused=True)
  total,D0=layout(o,q);s=starts(idx,total,D0);L["length_tuples"]+=1
  s=s[(s<n)&(rank[np.minimum(s,n-1)]>=0)]
  for i0 in s:
   i=int(i0);edge(i,i+total,[(i+d,i+d+l)for u,d,l,r in D0])
   if expired():return None,m,dict(L,seconds=perf_counter()-t,refused=True)
  for i in range(max(0,n-total+1),n):
   if rank[i]<0:continue
   S=partial(raw,i,total,D0)
   if S is not None:edge(i,n,S);L["censored_events"]+=1
 # All complete/censor assignments positive, event coalescence exact
 # enclosure (multiple distinct length paths to same rank interval).
 out=sorted((i,j,x)for (i,j),x in out.items());L["edges"]=len(out)
 return out,m,dict(L,seconds=perf_counter()-t,refused=False)

def display(d):
 if not d.m:return float("-inf")
 return log2(d.m)+d.e

def numeric_rates(edges,m,time_cap=30):
 t=perf_counter();g=np.arange(1,256,dtype=np.float64)/256;b=np.log2(1-g);G=np.log2(g);V=np.zeros(255);pending={};heap=[]
 for i,j,x in edges:
  if perf_counter()-t>=time_cap:return None,dict(seconds=perf_counter()-t,refused=True)
  while heap and heap[0]<=i:V=np.logaddexp2(V,pending.pop(heapq.heappop(heap)))
  z=V+G+(display(x.lo)+display(x.hi))/2-(j-i)*b
  if j in pending:pending[j]=np.logaddexp2(pending[j],z)
  else:pending[j]=z;heapq.heappush(heap,j)
 while heap:V=np.logaddexp2(V,pending.pop(heapq.heappop(heap)))
 val=V+m*b;j=int(np.argmax(val));return j+1,dict(seconds=perf_counter()-t,refused=False,display_raw_bits=float(val[j]),rates=255)

def exact_sparse(edges,m,g,A,time_cap=None):
 """Factor all m gate baseline launches out. Sum disjoint interval sets
 via first eligible reach and positive pending endpoint heap. No path
 renormalization, no cancellation even for huge raw/base ratios."""
 b=A.exact(F(256-g,256));G=A.exact(F(g,256));W=A.one;pending={};heap=[];powb={};t=perf_counter()
 for i,j,x in edges:
  if time_cap is not None and perf_counter()-t>=time_cap:raise TimeoutError("exact interval budget")
  while heap and heap[0]<=i:W=A.add(W,pending.pop(heapq.heappop(heap)))
  c=j-i
  if c not in powb:powb[c]=A.div(G,A.power(b,c))
  z=A.mul(W,A.mul(x,powb[c]))
  if j in pending:pending[j]=A.add(pending[j],z)
  else:pending[j]=z;heapq.heappush(heap,j)
 while heap:W=A.add(W,pending.pop(heapq.heappop(heap)))
 return A.mul(A.power(b,m),W)

def run(path,cp_path):
 total_start=perf_counter();raw=Path(path).read_bytes();cp=Path(cp_path).read_bytes();D,slots=ppmcp(cp)
 if len(raw)!=262144 or D!=4:raise ValueError("authorized FIT")
 t=perf_counter();P,disp,pm=ppm_scalar(raw,D,slots);prep=perf_counter()-t
 best,L,idx=proposal(raw,disp,D,time_cap=90)
 result=dict(scope="old authorized FIT only, proposal finite scope, no heldout",raw_bytes=len(raw),base_wire_bytes=len(cp),PPM_order=D,PPM_slots=slots,PPM_arena_bytes=slots*12,base_display_bits=float(disp.sum()),base_prep_seconds=prep,base_reference=pm,proposal=L,arms=[])
 for B in best:
  if B is None:continue
  o,M,s,g=B["ops"],B["M"],B["suffix"],B["gate"];out=dict(syntax=repr(o),M=M,suffix_hex=s.hex(),surrogate_gate=g,surrogate_paid_bits=B["surrogate"])
  A=Arithmetic(64);edges,m,C=compile_events(raw,P,o,M,s,idx,A,time_cap=60)
  out.update(compilation=C,eligible=m)
  if edges is None:out["status"]="refused";result["arms"].append(out);continue
  pick,R=numeric_rates(edges,m);g=g if pick is None else pick;w=pack(o,M,s,g);assert unpack(w)==(o,M,s,g)
  t=perf_counter();threshold=Dyadic(1,8*len(w))
  try:z=exact_sparse(edges,m,g,A,time_cap=60)
  except TimeoutError:
   out.update(status="verification_refused",wire_hex=w.hex(),wire_bytes=len(w),gate=g,rate_screen=R,exact_seconds=perf_counter()-t);result["arms"].append(out);continue
  sec=perf_counter()-t
  out.update(wire_hex=w.hex(),wire_bytes=len(w),full_wire_bytes=len(cp)+len(w),gate=g,rate_screen=R,ratio_lower=[str(z.lo.m),z.lo.e],ratio_upper=[str(z.hi.m),z.hi.e],raw_bits_display=[display(z.lo),display(z.hi)],paid_bits_display=[display(z.lo)-8*len(w),display(z.hi)-8*len(w)],status="paid_positive"if z.lo>threshold else "paid_rejected"if z.hi<=threshold else "unresolved",exact_seconds=sec,interval_arithmetic=dict(A.log))
  result["arms"].append(out)
 result.update(total_seconds=perf_counter()-total_start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 return result

if __name__=="__main__":
 print(json.dumps(run(sys.argv[1],sys.argv[2]),sort_keys=True))
