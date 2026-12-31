"""Exact structural mixture count sharing and common-BAS module wire.
Source-only full synchronized causal controller support. No raw data.
"""
from pathlib import Path
from collections import defaultdict,deque,Counter
from itertools import product
from fractions import Fraction
from hashlib import sha256
import struct,json,time,sys
import numpy as np
import shared_decode as C
from predictive_dfa_deploy import parse_module

def var(n):
 b=bytearray()
 while n>=128:b.append(128|(n&127));n>>=7
 b.append(n);return bytes(b)
def readvar(b,p):
 n=0;s=0
 while True:
  a=b[p];p+=1;n|=(a&127)<<s
  if a<128:
   if s and not a:raise ValueError("var")
   return n,p
  s+=7
def bas_len(m,p=0):
 if m[p:p+4]!=b"BAS1":raise ValueError("BAS")
 k=struct.unpack_from("<H",m,p+6)[0];return 8+4*k
def parts(m):
 if m[:4]==b"BAS1":
  if len(m)!=bas_len(m):raise ValueError("BAS framing")
  return m,b"\1"
 if m[:4]!=b"PDA1":raise ValueError("PDA")
 n=struct.unpack_from("<H",m,4)[0];b=m[6:6+n]
 if len(b)!=bas_len(b):raise ValueError("base")
 return b,m[6+n:]
def library_pack(modules):
 d=[parts(m)for m in modules]
 if not d:raise ValueError("library")
 ba=tuple(dict.fromkeys(a for a,b in d));ids={a:i for i,a in enumerate(ba)}
 return b"BML1"+var(len(d))+var(len(ba))+b"".join(ba)+b"".join(var(ids[a])+z for a,z in d)
def library_unpack(w):
 if w[:4]!=b"BML1":raise ValueError("tag")
 n,p=readvar(w,4);k,p=readvar(w,p);ba=[]
 for _ in range(k):b=w[p:p+bas_len(w,p)];p+=len(b);ba.append(b)
 out=[]
 for _ in range(n):
  j,p=readvar(w,p);b=ba[j]
  s=p;t=w[p];p+=1
  if t<1:raise ValueError("state count")
  if t==1:out.append(b);continue
  for _ in range(t):c=w[p+1];p+=2+2*c
  out.append(b"PDA1"+struct.pack("<H",len(b))+b+w[s:p])
 if p!=len(w):raise ValueError("framing")
 return tuple(out)

def reachable(ac,fs):
 # Full common base q (including BOS) and tuple of all controller states.
 # Compute actual reachable product once; all subset projections reused.
 dims=[len(f)for f in fs];S=list(product(*(range(n)for n in dims)));M=len(S);idx={x:i for i,x in enumerate(S)}
 A=len(fs[0][0]);T=np.asarray([[idx[tuple(f[s][y]for f,s in zip(fs,x))]for y in range(A)]for x in S],dtype=np.int64)
 K=len(ac["go"]);root=int(ac["root"])
 G=np.concatenate((np.asarray(ac["go"],dtype=np.int64),np.asarray(ac["go"][root:root+1],dtype=np.int64)),axis=0)
 start=K*M+idx[(0,)*len(fs)];seen=np.zeros((K+1)*M,dtype=np.bool_);seen[start]=True;Q=[start]
 for z in Q:
  q,s=divmod(z,M);y=G[q]*M+T[s]
  for u in np.unique(y):
   u=int(u)
   if not seen[u]:seen[u]=True;Q.append(u)
 V=tuple((q,)+S[s]for v in Q for q,s in [divmod(v,M)])
 return V,dict(reachable=len(V),product_bound=(K+1)*M,edge_visits=len(V)*A)
def projections(V,H):
 R=[] # one current row per hypothesis (q,s_h)
 for h in range(H):R.append(tuple((v[0],v[h+1])for v in V))
 return R
def determines(V,i,j):
 a={}
 for v in V:
  x=(v[0],v[i+1]);y=(v[0],v[j+1])
  if x in a and a[x]!=y:return False
  a[x]=y
 return True

def partitions(H):
 def gen(i,p):
  if i==H:yield tuple(tuple(x)for x in p);return
  for j in range(len(p)):
   p[j].append(i);yield from gen(i+1,p);p[j].pop()
  p.append([i]);yield from gen(i+1,p);p.pop()
 yield from gen(0,[])

def count_layouts(V,H,A):
 # Exact potential dense rows and joint worst scalar query demand over
 # reachable control tuple. Table key q + projected group controller tuple.
 # No expected distribution on states; all raw histories possible.
 R=projections(V,H);cache={}
 def group(g):
  if g in cache:return cache[g]
  keys=[(v[0],)+tuple(v[i+1]for i in g)for v in V];ids={x:i for i,x in enumerate(dict.fromkeys(keys))}
  posting={h:defaultdict(set)for h in g}
  for t,k in enumerate(keys):
   for h in g:posting[h][R[h][t]].add(ids[k])
  scans=[]
  for t in range(len(V)):
   ls=[posting[h][R[h][t]]for h in g]
   scans.append((len(set.union(*ls)),sum(map(len,ls))))
  cache[g]=(len(ids),tuple(scans));return cache[g]
 out=[]
 for p in partitions(H):
  z=[group(g)for g in p];rows=sum(a for a,b in z)
  reads=[sum(x[1][t][0]for x in z)for t in range(len(V))]
  adds=[sum(x[1][t][1]for x in z)for t in range(len(V))]
  # One shared row read can contribute to several member sums. Separate
  # read/add/write abstract consumers, not CPU/GPU measured times.
  out.append(dict(groups=p,potential_rows=rows,potential_count_cells=rows*(A+1),row_updates_per_raw=len(p),worst_distinct_row_reads=max(reads),worst_row_contributions=max(adds)))
 def dom(a,b):
  fields=("potential_rows","row_updates_per_raw","worst_distinct_row_reads","worst_row_contributions")
  return all(a[x]<=b[x]for x in fields)and any(a[x]<b[x]for x in fields)
 front=[a for a in out if not any(dom(b,a)for b in out)]
 return out,front
class ProductCounts:
 """Sparse exact table keyed by common q/controller tuple, group projection.
 All input q values must be causal, supplied by shared base. Runtime query
 direct scan reference; packed posting index/aggregate prices separate.
 """
 def __init__(self,fs,groups):
  self.fs=tuple(fs);self.groups=tuple(tuple(g)for g in groups);self.s=[0]*len(fs);self.C=[defaultdict(Counter)for _ in groups]
  self.which={h:j for j,g in enumerate(groups)for h in g}
 def observe(self,q,y):
  for j,g in enumerate(self.groups):self.C[j][(q,)+tuple(self.s[h]for h in g)][y]+=1
  self.s=[f[s][y]for f,s in zip(self.fs,self.s)]
 def read(self,h,q,s=None):
  if s is None:s=self.s[h]
  j=self.which[h];g=self.groups[j];i=g.index(h)+1;out=Counter()
  for k,c in self.C[j].items():
   if k[0]==q and k[i]==s:out.update(c)
  return out
def fine_masks(V,fs,rep,K):
 H=len(fs);S=len(fs[rep]);width=(S+7)//8
 R=[0]*K;M={(h,k):[0]*K for h in range(H)if h!=rep for k in range(len(fs[h])-1)};seen={}
 for v in V:
  q=v[0];x=v[rep+1];r=(q,x);z=tuple(v[1:])
  if r in seen and seen[r]!=z:raise ValueError("not a fine representative")
  seen[r]=z;R[q]|=1<<x
  for h in range(H):
   if h!=rep and v[h+1]<len(fs[h])-1:M[h,v[h+1]][q]|=1<<x
 # All entries derived from actual graph. Last coarse label implicit
 # complement within reachable fine mask (not full S alphabet).
 out=bytearray()
 for q in range(K):
  out.extend(R[q].to_bytes(width,"little"))
  for h in range(H):
   if h==rep:continue
   for j in range(len(fs[h])-1):out.extend(M[h,j][q].to_bytes(width,"little"))
 for q,x in seen:
  for h in range(H):
   if h==rep:continue
   z=next((j for j in range(len(fs[h])-1)if (M[h,j][q]>>x)&1),len(fs[h])-1)
   if z!=seen[q,x][h]:raise AssertionError("projection")
 return bytes(out),dict(rep=rep,width=width,reachable_rows=len(seen),metadata_bytes=len(out),reach_mask_bytes=K*width,extra_group_mask_bytes=len(out)-K*width)
def report(base,modules):
 t=time.perf_counter();r,G=C.parse(base);ac,_=C.compile_ac(r,G);K=len(ac["go"])+1
 p=[parse_module(m,K)for m in modules];fs=[f for e,f in p]
 w=library_pack(modules);assert library_unpack(w)==tuple(modules);v,z=reachable(ac,fs)
 H=len(fs);out,front=count_layouts(v,H,256)
 rep=next((i for i in range(H)if all(determines(v,i,j)for j in range(H))),None)
 masks=None
 if rep is not None:
  z0,masks=fine_masks(v,fs,rep,K);masks["sha256"]=sha256(z0).hexdigest()
 return dict(base_contexts=K,controller_states=list(map(len,fs)),library_bytes=len(w),naive_module_bytes=sum(map(len,modules)),
  largest_point_module_bytes=max(map(len,modules)),bas_blocks=len(set(parts(m)[0]for m in modules)),shared_library_sha=sha256(w).hexdigest(),
  shared_library_hex=w.hex(),all_reconstructed_exact=True,reach=z,
  row_determines=[[determines(v,i,j)for j in range(H)]for i in range(H)],
  layouts=out,frontier=front,fine_masks=masks,seconds=time.perf_counter()-t,
  scope="source-only exact potential count rows; no actual occupied RAM, distribution, likelihood or throughput")
if __name__=="__main__":
 b=Path(sys.argv[1]).read_bytes();m=[Path(x).read_bytes()for x in sys.argv[2:]]
 print(json.dumps(report(b,m),sort_keys=True))
