"""Exact native count arena and shared marginal layouts for structural
Dirichlet controller mixtures. Physical metadata and count payload explicit;
Python object overhead and compilation work separate.
"""
from collections import defaultdict,Counter
from itertools import combinations,product
from math import prod
from bisect import bisect_right
import sys
from bayes_structure_share import reachable,partitions,count_layouts

def width(maxval):return max(1,(int(maxval).bit_length()+7)//8)
def packints(x,w):return b"".join(int(a).to_bytes(w,"little")for a in x)
def get(b,i,w):return int.from_bytes(b[i*w:(i+1)*w],"little")
def put(b,i,w,x):b[i*w:(i+1)*w]=int(x).to_bytes(w,"little")
def bits(x):
 while x:
  j=(x&-x).bit_length()-1;yield j;x^=1<<j
class PackedIndex:
 def __init__(self,keys,domain,*,max_probes=None,fine=None):
  """keys sorted unique packed mixed-radix ints, rowid positional.
  actual dense/sparse or per-q fine mask+offset, all exact. Choose smallest
  physical metadata among allowed worst abstract key probe limits."""
  self.R=len(keys);self.domain=domain;self.kw=width(domain-1);self.rw=width(self.R)
  arms=[(self.R*self.kw, max(1,self.R.bit_length()+1),"sparse"),(domain*self.rw,1,"dense")]
  if fine is not None:
   K,S=fine;mw=width((1<<S)-1);ow=width(self.R)
   arms.append((K*mw+(K+1)*ow,2,"fine"))
  arms=[z for z in arms if max_probes is None or z[1]<=max_probes]
  if not arms:raise ValueError("key probe cap")
  self.size,self.probe_limit,self.mode=min(arms);self.mem=[]
  if self.mode=="sparse":self.key=packints(keys,self.kw);self.mem.append(self.key)
  elif self.mode=="dense":
   self.idx=bytearray(domain*self.rw)
   for i,k in enumerate(keys):put(self.idx,k,self.rw,i+1)
   self.mem.append(self.idx)
  else:
   self.K,self.S=fine;self.mw=width((1<<self.S)-1);self.ow=width(self.R)
   m=[0]*self.K
   for x in keys:q,s=divmod(x,self.S);m[q]|=1<<s
   off=[0]
   for x in m:off.append(off[-1]+x.bit_count())
   if off[-1]!=self.R:raise AssertionError("rank")
   self.mask=packints(m,self.mw);self.offset=packints(off,self.ow);self.mem.extend((self.mask,self.offset))
  if sum(map(len,self.mem))!=self.size:raise AssertionError("index bytes")
 def lookup(self,k):
  if not 0<=k<self.domain:raise KeyError(k)
  if self.mode=="dense":
   p=get(self.idx,k,self.rw)
   if not p:raise KeyError(k)
   return p-1
  if self.mode=="fine":
   q,s=divmod(k,self.S);m=get(self.mask,q,self.mw)
   if not (m>>s&1):raise KeyError(k)
   return get(self.offset,q,self.ow)+(m&((1<<s)-1)).bit_count()
  a=0;b=self.R
  while a<b:
   i=(a+b)//2
   if get(self.key,i,self.kw)<k:a=i+1
   else:b=i
  if a>=self.R or get(self.key,a,self.kw)!=k:raise KeyError(k)
  return a
class Group:
 def __init__(self,V,K,S,members,*,max_key_probes=None):
  self.K=K;self.S=S;self.members=tuple(members)
  # Choose minimum mixed-radix domain key subset determining all group row
  # identities on the exact reachable synchronized product. No assumption
  # a priori of a fine rep; q is always part of the address.
  full=tuple(dict.fromkeys((v[0],)+tuple(v[i+1]for i in members)for v in V));R=len(full)
  arms=[]
  for n in range(len(members)+1):
   for g in combinations(members,n):
    p=[members.index(i)+1 for i in g]
    if len({(v[0],)+tuple(v[j]for j in p)for v in full})==R:
     fine=(K,S[g[0]])if len(g)==1 else None;domain=K*prod(S[i]for i in g)
     # projected key domain vs exact population; index choice rechecked.
     arms.append((domain,len(g),g,fine))
  if not arms:raise AssertionError("full key")
  domain,_,key,fine=min(arms);self.key=key
  def nkey(v):
   x=v[0]
   for h in key:x=x*S[h]+v[members.index(h)+1]
   return x
  ordered=sorted(full,key=nkey);self.R=R;self.index=PackedIndex([nkey(v)for v in ordered],domain,max_probes=max_key_probes,fine=fine)
  self.proj={};rw=self.index.rw
  # Fine bitmask mode is valid whenever a SINGLE chosen controller row
  # determines group; general CSR always available. Choose exact bytes.
  self.rep=key[0]if len(key)==1 else None
  for h in members:
   if not self.key:self.proj[h]=("qself",);continue
   if h==self.rep:self.proj[h]=("self",);continue
   p=members.index(h)+1;T=[[]for _ in range(K*S[h])]
   for i,v in enumerate(ordered):T[v[0]*S[h]+v[p]].append(i)
   off=[0];ids=[]
   for a in T:ids.extend(a);off.append(len(ids))
   csr=(packints(off,rw),packints(ids,rw))
   m=None
   if self.rep is not None:
    k=members.index(self.rep)+1;Sr=S[self.rep];mw=width((1<<Sr)-1)
    Rmask=[0]*K;M=[0]*(K*(S[h]-1))
    for v in ordered:
     q=v[0];Rmask[q]|=1<<v[k]
     if v[p]<S[h]-1:M[q*(S[h]-1)+v[p]]|=1<<v[k]
    # Shared reach mask already in fine index; otherwise publish it once here.
    reach=self.index.mask if self.index.mode=="fine" else packints(Rmask,mw)
    m=(reach,packints(M,mw),mw,self.index.mode!="fine")
   costcsr=sum(map(len,csr));costmask=(len(m[1])+(len(m[0])if m[3]else 0))if m is not None else None
   self.proj[h]=("mask",)+m if m is not None and costmask<=costcsr else("csr",)+csr
  # Inverse row information for exact histogram evidence rebuild. If a
  # compact fine rank, derive q and s from q prefix offsets/masks and all
  # member labels from projection masks; otherwise actual packed rows.
  self.inverse=None;self.qw=width(K-1);self.sw={h:width(S[h]-1)for h in members}
  can_derive=self.rep is not None and self.index.mode=="fine" and all(p[0]in("self","mask")for p in self.proj.values())
  if not can_derive:
   self.stride=self.qw+sum(self.sw.values())
   self.inverse=b"".join(int(v[0]).to_bytes(self.qw,"little")+b"".join(int(v[j+1]).to_bytes(self.sw[h],"little")for j,h in enumerate(members))for v in ordered)
  mem=[self.index.size]
  for p in self.proj.values():
   if p[0]=="csr":mem.extend((len(p[1]),len(p[2])))
   elif p[0]=="mask":mem.append(len(p[2])+(len(p[1])if p[4]else 0))
  if self.inverse is not None:mem.append(len(self.inverse))
  self.metadata=sum(mem);self.rw=rw
  # Compile-time independent roundtrip every actual group row and member.
  for i,v in enumerate(ordered):
   if self.info(i)!=v:raise AssertionError("inverse")
   for j,h in enumerate(members):
    if i not in self.rows(h,v[0],v[j+1]):raise AssertionError("posting")
 def current(self,q,s):
  x=q
  for h in self.key:x=x*self.S[h]+s[h]
  return self.index.lookup(x)
 def mask_for(self,p,q,h,s):
  _,reach,M,w,_=p;R=get(reach,q,w)
  if s==self.S[h]-1:
   z=0
   for j in range(s):z|=get(M,q*s+j,w)
   return R^z
  return get(M,q*(self.S[h]-1)+s,w)
 def rows(self,h,q,s):
  p=self.proj[h]
  if p[0]=="self":return (self.index.lookup(q*self.S[h]+s),)
  if p[0]=="qself":return (self.index.lookup(q),)
  if p[0]=="csr":
   a=q*self.S[h]+s;l=get(p[1],a,self.rw);r=get(p[1],a+1,self.rw)
   return tuple(get(p[2],i,self.rw)for i in range(l,r))
  m=self.mask_for(p,q,h,s)
  return tuple(self.index.lookup(q*self.S[self.rep]+j)for j in bits(m))
 def info(self,i):
  if not 0<=i<self.R:raise KeyError(i)
  if self.inverse is not None:
   b=self.inverse[i*self.stride:(i+1)*self.stride];q=int.from_bytes(b[:self.qw],"little");p=self.qw;z=[q]
   for h in self.members:w=self.sw[h];z.append(int.from_bytes(b[p:p+w],"little"));p+=w
   return tuple(z)
  # Offsets monotone, possibly duplicate for unreachable q.
  lo=0;hi=self.K
  while lo<hi:
   m=(lo+hi)//2
   if get(self.index.offset,m+1,self.index.ow)<=i:lo=m+1
   else:hi=m
  q=lo;a=i-get(self.index.offset,q,self.index.ow);m=get(self.index.mask,q,self.index.mw)
  j=next(x for k,x in enumerate(bits(m))if k==a);out=[q]
  for h in self.members:
   if h==self.rep:out.append(j)
   else:out.append(next(s for s in range(self.S[h])if self.mask_for(self.proj[h],q,h,s)>>j&1))
  return tuple(out)
 def stats(self):return dict(members=self.members,key=self.key,rows=self.R,index=self.index.mode,metadata_bytes=self.metadata,projection_modes={str(h):z[0]for h,z in self.proj.items()},inverse=bool(self.inverse))

class DenseArena:
 def __init__(self,R,A,H):
  self.R=R;self.A=A;self.H=H;self.w=width(H);self.b=bytearray(R*(A+1)*self.w);self.log=Counter()
 def n(self,r):self.log["total_reads"]+=1;return get(self.b,r*(self.A+1),self.w)
 def scalar(self,r,y):self.log["counter_reads"]+=1;return get(self.b,r*(self.A+1)+1+y,self.w)
 def row(self,r):
  a=self.n(r);v=[]
  if a:
   for y in range(self.A):
    x=self.scalar(r,y)
    if x:v.append((y,x))
  return a,v
 def observe(self,r,y):
  # caller prechecks horizon; no overflow on legal update.
  i=r*(self.A+1);j=i+y+1
  put(self.b,i,self.w,get(self.b,i,self.w)+1);put(self.b,j,self.w,get(self.b,j,self.w)+1);self.log["writes"]+=2
 def occupied(self):
  for r in range(self.R):
   if self.n(r):yield r
 def bytes(self):return len(self.b)
 def physical(self):return sys.getsizeof(self.b)
class SparseArena:
 def __init__(self,R,A,H):
  if A>256:raise ValueError("byte symbols")
  self.R=R;self.A=A;self.H=H;self.w=width(H);self.rw=width(R-1);self.data={};self.log=Counter()
 def n(self,r):
  self.log["total_reads"]+=1;b=self.data.get(r);return int.from_bytes(b[:self.w],"little")if b is not None else 0
 def seek(self,b,y):
  w=1+self.w;l=0;r=(len(b)-self.w)//w
  while l<r:
   m=(l+r)//2;self.log["index_probes"]+=1
   if b[self.w+m*w]<y:l=m+1
   else:r=m
  return self.w+l*w
 def scalar(self,r,y):
  self.log["counter_reads"]+=1;b=self.data.get(r)
  if b is None:return 0
  p=self.seek(b,y)
  return int.from_bytes(b[p+1:p+1+self.w],"little")if p<len(b)and b[p]==y else 0
 def row(self,r):
  self.log["total_reads"]+=1;b=self.data.get(r)
  if b is None:return 0,()
  n=int.from_bytes(b[:self.w],"little");z=[]
  for p in range(self.w,len(b),1+self.w):z.append((b[p],int.from_bytes(b[p+1:p+1+self.w],"little")))
  self.log["counter_reads"]+=len(z);return n,z
 def observe(self,r,y):
  b=self.data.get(r)
  if b is None:b=bytearray(self.w);self.data[r]=b
  n=int.from_bytes(b[:self.w],"little");b[:self.w]=(n+1).to_bytes(self.w,"little")
  p=self.seek(b,y)
  if p<len(b)and b[p]==y:
   z=int.from_bytes(b[p+1:p+1+self.w],"little");b[p+1:p+1+self.w]=(z+1).to_bytes(self.w,"little")
  else:
   self.log["suffix_bytes_moved"]+=len(b)-p;b[p:p]=bytes([y])+(1).to_bytes(self.w,"little")
  self.log["writes"]+=2
 def occupied(self):return iter(self.data)
 def bytes(self):return sum(len(b)+self.rw for b in self.data.values()) # portable packed sparse rows+ID; Python dict overhead separate
 def physical(self):return sys.getsizeof(self.data)+sum(sys.getsizeof(k)+sys.getsizeof(v)for k,v in self.data.items())

def arena_caps(R,A,H):
 w=width(H);rw=width(R-1)
 return {"dense":R*(A+1)*w,"sparse":min(R,H)*(w+rw)+min(R*A,H)*(1+w)}
def all_layouts(V,K,S,A,H,*,max_key_probes=None,storage="auto",memory_cap=None,max_reads=None,ledger=None):
 Hm=len(S);costs,_=count_layouts(V,Hm,A);spec={}
 ans=[]
 for a in costs:
  if max_reads is not None and a["worst_distinct_row_reads"]>max_reads:continue
  p=tuple(tuple(g)for g in a["groups"]);groups=[];mem=0;types=[]
  for g in p:
   if g not in spec:spec[g]=Group(V,K,S,g,max_key_probes=max_key_probes)
   d=spec[g];caps=arena_caps(d.R,A,H)
   k=min(caps,key=caps.__getitem__)if storage=="auto"else storage
   mem+=d.metadata+caps[k];types.append(k);groups.append(d)
  z=dict(**a,metadata_bytes=sum(g.metadata for g in groups),logical_cap_bytes=mem,storage=types,key_modes=[g.index.mode for g in groups])
  if(memory_cap is None or mem<=memory_cap)and(max_reads is None or a["worst_distinct_row_reads"]<=max_reads):ans.append((z,groups))
 if ledger is not None:ledger.update(all_candidate_metadata=sum(d.metadata for d in spec.values()),candidate_groups=len(spec))
 return ans

class Store:
 def __init__(self,groups,types,A,H):
  self.groups=tuple(groups);self.H=H;self.A=A;self.t=0;self.J=sum(len(g.members)for g in groups)
  self.which={h:j for j,g in enumerate(groups)for h in g.members}
  if set(self.which)!=set(range(self.J)):raise ValueError("partition")
  self.a=[(DenseArena if k=="dense"else SparseArena)(g.R,A,H)for g,k in zip(groups,types)]
  self.log=Counter()
 def member_sets(self,q,s):
  return tuple(frozenset((j,r)for r in self.groups[j].rows(h,q,s[h]))for h in range(self.J)for j in [self.which[h]])
 def atoms(self,sets):
  M=defaultdict(int)
  for h,S in enumerate(sets):
   for x in S:M[x]|=1<<h
  G=defaultdict(list)
  for x,m in M.items():G[m].append(x)
  return G
 def scalar(self,q,s,y=None,cache=None):
  sets=self.member_sets(q,s);G=self.atoms(sets);J=self.J
  N=[0]*J;C=[0]*J
  def read(j,r):
   k=(j,r)
   if cache is not None and k in cache:self.log["row_cache_hits"]+=1;return cache[k][0],cache[k][1].get(y,0)if y is not None else 0
   self.log["row_probes"]+=1;return self.a[j].n(r),self.a[j].scalar(r,y)if y is not None else 0
  # Every exact fine row read once. Compare nested-chain cumulative vs
  # arbitrary atom plan by shape. For arbitrary, one aggregate per atom.
  order=sorted(range(J),key=lambda i:len(sets[i]));chain=all(sets[i]<=sets[j]for i,j in zip(order,order[1:]))
  if chain:
   prev=frozenset();n=c=0
   for h in order:
    for j,r in sets[h]-prev:
     a,b=read(j,r);n+=a;c+=b
    N[h]=n;C[h]=c;prev=sets[h]
   self.log["chain_queries"]+=1;return tuple(N),tuple(C)
  for m,L in G.items():
   n=c=0
   for j,r in L:
    a,b=read(j,r);n+=a;c+=b
   for h in bits(m):N[h]+=n;C[h]+=c;self.log["atom_contributions"]+=1
  self.log["atom_queries"]+=1;return tuple(N),tuple(C)
 def read_full(self,j,r,cache=None,cache_cap=None):
  k=(j,r)
  if cache is not None and k in cache:self.log["row_cache_hits"]+=1;return cache[k]
  n,p=self.a[j].row(r);c=dict(p);self.log["row_probes"]+=1
  if cache is not None and(cache_cap is None or sum(1+len(z)for a,z in cache.values())+1+len(c)<=cache_cap):
   cache[k]=(n,c);self.log["max_query_row_cache_cells"]=max(self.log["max_query_row_cache_cells"],sum(1+len(z)for a,z in cache.values()))
  return n,c
 def member_full(self,h,q,s,cache=None,cache_cap=None):
  j=self.which[h];N=0;C=Counter()
  for r in self.groups[j].rows(h,q,s[h]):
   n,c=self.read_full(j,r,cache,cache_cap);N+=n;C.update(c)
  self.log["member_probe"]+=1;return N,C
 def full_atoms(self,q,s,cache=None,cache_cap=None):
  sets=self.member_sets(q,s);G=self.atoms(sets);N=[0]*self.J;out={}
  for m,L in G.items():
   n=0;C=Counter()
   for j,r in L:
    a,b=self.read_full(j,r,cache,cache_cap);n+=a;C.update(b)
   for h in bits(m):N[h]+=n
   if sum(C.values())!=n:raise AssertionError("counts")
   out[m]=C
  self.log["full_atom_queries"]+=1;return tuple(N),out
 def observe(self,q,s,y):
  if self.t>=self.H:raise OverflowError("declared horizon")
  ids=[g.current(q,s)for g in self.groups]
  for a,r in zip(self.a,ids):a.observe(r,y)
  self.t+=1
 def marginals(self):
  """Exact current histogram evidence by projecting one raw q at a time.
  References yield temporary per-q row histograms, no persistent member
  shadow counts. Occupied row sort metadata and temporary records charged."""
  rows=[]
  for j,(g,a)in enumerate(zip(self.groups,self.a)):
   for r in a.occupied():
    v=g.info(r);rows.append((v[0],j,r,v))
  rows.sort();self.log["rebuild_occupied_rows"]+=len(rows);self.log["max_rebuild_row_index_records"]=max(self.log["max_rebuild_row_index_records"],len(rows));q0=None;C=defaultdict(Counter)
  for q,j,r,v in rows:
   if q0 is not None and q!=q0:yield q0,C;C=defaultdict(Counter)
   q0=q;n,p=self.a[j].row(r)
   for k,h in enumerate(self.groups[j].members):C[h,v[k+1]].update(dict(p))
  if q0 is not None:yield q0,C
 def footprint(self):return dict(logical_count_bytes=sum(a.bytes()for a in self.a),packed_metadata=sum(g.metadata for g in self.groups),python_arena_shallow_bytes=sum(a.physical()for a in self.a),arena_logs=[dict(a.log)for a in self.a],consumer=dict(self.log))
