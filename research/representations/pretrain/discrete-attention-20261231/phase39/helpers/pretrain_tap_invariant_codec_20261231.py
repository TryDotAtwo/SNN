"""Lossless source-only invariant encoding of a frozen causal chunk policy.

No raw corpus. The common compiled raw Moore automaton and model bytes define
canonical state order and structural equivalence classes. Exact policy map
is the only information encoded. New TAP3 law equals existing TAP2 on all q.
"""
from collections import Counter,deque,defaultdict
from math import comb
from pathlib import Path
from hashlib import sha256
import struct,json,time,sys
import numpy as np

def var(x):
 if x<0:raise ValueError("varuint")
 z=bytearray()
 while x>=128:z.append((x&127)|128);x>>=7
 z.append(x);return bytes(z)
def blob(x):return var(len(x))+x
class Reader:
 def __init__(self,b):self.b=b;self.p=0
 def take(self,n):
  if n<0 or n>len(self.b)-self.p:raise ValueError("EOF")
  x=self.b[self.p:self.p+n];self.p+=n;return x
 def u(self,n):return int.from_bytes(self.take(n),"little")
 def var(self):
  x=0;k=0
  while True:
   n=self.u(1);x|=(n&127)<<k
   if n<128:
    if k and not n:raise ValueError("noncanonical")
    return x
   k+=7
 def obj(self):return self.take(self.var())
 def end(self):
  if self.p!=len(self.b):raise ValueError("trailing")
def token(x):
 if not x:raise ValueError("empty")
 x.decode("utf-8");return x

def parse_tap2(cp):
 r=Reader(cp)
 if r.take(4)!=b"TAP2":raise ValueError("tag")
 inner=r.take(r.u(4));m=r.u(1);n=r.u(2);out={}
 def add(q,g,w):
  if q in out or not 1<=g<=255:raise ValueError("rule")
  out[q]=(g,token(w))
 if m==0:
  for _ in range(n):q=r.var();g=r.u(1);add(q,g,r.obj())
 elif m in(1,2):
  d=[token(r.obj())for _ in range(r.var())]
  if len(set(d))!=len(d):raise ValueError("dictionary")
  if m==1:
   for _ in range(n):q=r.var();g=r.u(1);j=r.var();add(q,g,d[j])
  else:
   for q in range(r.var()):
    i=r.var()
    if i:add(q,r.u(1),d[i-1])
 else:raise ValueError("mode")
 if len(out)!=n:raise ValueError("count")
 r.end();return inner,out

class Machine:
 def __init__(self,go,out,root,rows):
  self.go=np.asarray(go);self.out=np.asarray(out);self.K=len(go);self.Q=self.K+1;self.root=root;self.rows=np.asarray(rows);self.M=len(rows)-1
  if self.go.shape!=(self.K,256)or len(self.out)!=self.K or self.rows.shape!=(self.M+1,255)or not 0<=root<self.K or np.min(self.go)<0 or np.max(self.go)>=self.K or np.min(self.out)<0 or np.max(self.out)>=self.M:raise ValueError("machine")
 def structure(self):
  # Unique shortest lexicographic path from root is a semantic state key.
  # Ordered labelled BFS realizes this without enumerating strings.
  rank=[-1]*self.K;order=[self.root];rank[self.root]=0
  for q in order:
   for j in self.go[q].tolist():
    if rank[j]<0:rank[j]=len(order);order.append(j)
  if len(order)!=self.K:raise ValueError("unreachable state; use direct fallback")
  order.append(self.K) # distinguished BOS, outside regular suffix machine
  # Natural output-orbit partition, independent of output class IDs.
  c=defaultdict(list)
  for q in order[:-1]:c[self.rows[int(self.out[q])].tobytes()].append(q)
  groups=[tuple(c[k])for k in sorted(c)]+[(self.K,)]
  return tuple(order),tuple(groups)
def parse_machine(abi,inner):
 # Verify exact embedded base CP equality. UAP1 wraps IAC1(raw CGM+provider).
 if inner[:8]!=b"UAP1IAC1":raise ValueError("inner")
 n=struct.unpack_from("<I",inner,8)[0];base=inner[12:12+n]
 r=Reader(abi)
 if r.take(4)!=b"BCM1"or r.take(r.u(4))!=base:raise ValueError("base ABI mismatch")
 K,M,root,w=struct.unpack("<IIIB",r.take(13))
 if w not in(2,4):raise ValueError("width")
 go=np.frombuffer(r.take(K*256*w),dtype="<u2"if w==2 else "<u4").reshape(K,256)
 out=np.frombuffer(r.take(K*4),dtype="<u4");rows=np.frombuffer(r.take((M+1)*255),dtype="u1").reshape(M+1,255)
 r.take((M+1)*256);r.end()
 if len({row.tobytes()for row in rows[:-1]})!=M:raise ValueError("output class ABI")
 return Machine(go,out,root,rows)

def subset_rank(indices):return sum(comb(j,i+1)for i,j in enumerate(indices))
def subset_unrank(n,k,r):
 if not 0<=r<comb(n,k):raise ValueError("subset rank")
 a=[0]*k;hi=n-1
 for i in range(k,0,-1):
  lo=i-1
  while lo<hi:
   m=(lo+hi+1)//2
   if comb(m,i)<=r:lo=m
   else:hi=m-1
  a[i-1]=lo;r-=comb(lo,i);hi=lo-1
 if r:raise ValueError("rank residual")
 return a
def width(radix):
 if radix<1:raise ValueError("radix")
 return ((radix-1).bit_length()+7)//8
def mixed_encode(pairs):
 z=0;m=1
 for r,d in pairs:
  if not 0<=r<d:raise ValueError("digit")
  z+=m*r;m*=d
 return z.to_bytes(width(m),"little"),m
def mixed_decode(r,radices):
 m=1
 for d in radices:
  if d<1:raise ValueError("radix")
  m*=d
 x=r.u(width(m))
 if x>=m:raise ValueError("rank range")
 out=[]
 for d in radices:x,z=divmod(x,d);out.append(z)
 if x:raise ValueError("rank residual")
 return out,m
def partition_digits(labels,counts):
 # labels 0=OFF, 1..K; counts for nonzero labels. All partitions represented
 # exactly once by mixed combinadic digits, with OFF implicit.
 remain=list(labels);pairs=[]
 for j,k in enumerate(counts,1):
  z=[i for i,y in enumerate(remain)if y==j]
  if len(z)!=k:raise ValueError("count")
  pairs.append((subset_rank(z),comb(len(remain),k)))
  remain=[y for y in remain if y!=j]
 if any(remain):raise ValueError("unknown label")
 return pairs
def radices(n,counts):
 out=[]
 for k in counts:
  if not 0<=k<=n:raise ValueError("count")
  out.append(comb(n,k));n-=k
 return out
def partition_unrank(n,counts,digits):
 rem=list(range(n));labels=[0]*n
 for j,(k,v) in enumerate(zip(counts,digits),1):
  ids=subset_unrank(len(rem),k,v);s=set(ids)
  for i in ids:labels[rem[i]]=j
  rem=[x for i,x in enumerate(rem)if i not in s]
 return labels

def flat_body(order,labels,k):
 x=[labels.get(q,0)for q in order];c=[x.count(j)for j in range(1,k+1)]
 r,rad=mixed_encode(partition_digits(x,c));return b"".join(var(n)for n in c)+r,{"rank_bits":(rad-1).bit_length(),"counts":c}
def decode_flat(r,order,k):
 c=[r.var()for _ in range(k)];d,_=mixed_decode(r,radices(len(order),c));x=partition_unrank(len(order),c,d)
 return {q:y for q,y in zip(order,x)if y}

def hier_body(groups,labels,k):
 # Intrinsic output class admits arbitrary count vector, not a hand-chosen
 # class subset. Use preexisting OFF and one-member profiles; additional
 # repeated profiles encoded once. Membership inside each class exact.
 profiles=[(0,)*k]+[tuple(int(i==j)for i in range(k))for j in range(k)]
 c0=len(profiles)
 values=[tuple(sum(labels.get(q,0)==j for q in G)for j in range(1,k+1))for G in groups]
 extra=sorted(set(values)-set(profiles));profiles+=extra;ids={p:i for i,p in enumerate(profiles)}
 cls=[ids[p]for p in values];counts=[cls.count(j)for j in range(1,len(profiles))]
 b=bytearray(var(len(extra)))
 for p in extra:
  nz=[(j,n)for j,n in enumerate(p)if n];b.extend(var(len(nz)))
  for j,n in nz:b.extend(var(j)+var(n))
 b.extend(b"".join(var(n)for n in counts))
 a,cr=mixed_encode(partition_digits(cls,counts));b.extend(a)
 pairs=[]
 for g,p in zip(groups,values):pairs.extend(partition_digits([labels.get(q,0)for q in g],p))
 a,ir=mixed_encode(pairs);b.extend(a)
 return bytes(b),{"class_rank_bits":(cr-1).bit_length(),"member_rank_bits":(ir-1).bit_length(),"extra_profiles":len(extra),"positive_classes":sum(any(p)for p in values),"profiles":counts}
def decode_hier(r,groups,k):
 profiles=[(0,)*k]+[tuple(int(i==j)for i in range(k))for j in range(k)]
 for _ in range(r.var()):
  p=[0]*k
  for _ in range(r.var()):
   j=r.var();v=r.var()
   if j>=k or p[j]or not v:raise ValueError("profile")
   p[j]=v
  p=tuple(p)
  if p in profiles:raise ValueError("profile duplicate")
  profiles.append(p)
 counts=[r.var()for _ in range(len(profiles)-1)]
 a,_=mixed_decode(r,radices(len(groups),counts));x=partition_unrank(len(groups),counts,a)
 rad=[d for G,j in zip(groups,x)for d in radices(len(G),profiles[j])]
 a,_=mixed_decode(r,rad);out={};p=0
 for G,j in zip(groups,x):
  xx=partition_unrank(len(G),profiles[j],a[p:p+k]);p+=k
  out.update((q,z)for q,z in zip(G,xx)if z)
 return out

def encode(inner,rules,machine):
 order,groups=machine.structure();K=machine.Q
 if any(not 0<=q<K or not 1<=g<=255 for q,(g,w)in rules.items()):raise ValueError("state")
 if not rules:return [(inner,{"mode":"absent"})]
 d=sorted({token(w)for _,w in rules.values()});ids={w:i+1 for i,w in enumerate(d)}
 labels={q:ids[w]for q,(g,w)in rules.items()}
 gates=bytes(rules[q][0]for q in order if q in rules)
 header=b"TAP3"+struct.pack("<I",len(inner))+inner
 dictionary=var(len(d))+b"".join(blob(w)for w in d)
 out=[]
 for m,bf in enumerate((lambda:flat_body(order,labels,len(d)),lambda:hier_body(groups,labels,len(d)))):
  b,z=bf();wire=header+bytes([m])+dictionary+b+gates
  out.append((wire,{"mode":m,"bytes":len(wire),"extension":len(wire)-len(inner),"body_bytes":len(b),"dictionary_bytes":len(dictionary),"gate_bytes":len(gates),**z}))
 return out
def decode(cp,inner,machine):
 if cp==inner:return {}
 r=Reader(cp)
 if r.take(4)!=b"TAP3"or r.take(r.u(4))!=inner:raise ValueError("wrapper")
 m=r.u(1);d=[token(r.obj())for _ in range(r.var())]
 if not d or len(d)!=len(set(d)):raise ValueError("dict")
 order,groups=machine.structure()
 labels=decode_flat(r,order,len(d))if m==0 else decode_hier(r,groups,len(d))if m==1 else None
 if labels is None:raise ValueError("mode")
 out={}
 for q in order:
  if q in labels:
   g=r.u(1)
   if not g:raise ValueError("zero gate")
   out[q]=(g,d[labels[q]-1])
 r.end();return out

def report(cp,abi):
 t=time.perf_counter();inner,rules=parse_tap2(cp);machine=parse_machine(abi,inner);compile_time=time.perf_counter()-t
 t=time.perf_counter();arms=encode(inner,rules,machine);enc_time=time.perf_counter()-t
 o,G=machine.structure();assert len(o)==machine.Q
 dec=[]
 for w,z in arms:
  t=time.perf_counter();decoded=decode(w,inner,machine)
  assert decoded==rules
  assert all(decoded.get(q)==rules.get(q)for q in o)
  dec.append({**z,"decode_seconds":time.perf_counter()-t,"all_q_checks":len(o),"sha256":sha256(w).hexdigest()})
 best=min(arms,key=lambda x:len(x[0]));wire,meta=best
 # Invariance under arbitrary raw state renumbering preserving byte labels.
 # Verify on the actual frozen automaton (not a raw corpus).
 perm=np.arange(machine.K-1,-1,-1);newgo=np.empty_like(machine.go);newgo[perm]=perm[machine.go]
 newout=np.empty_like(machine.out);newout[perm]=machine.out
 mm=Machine(newgo,newout,int(perm[machine.root]),machine.rows)
 nr={(int(perm[q])if q<machine.K else machine.K):r for q,r in rules.items()}
 other=encode(inner,nr,mm);assert [x[0]for x in other]==[x[0]for x in arms]
 for w,_ in other:assert decode(w,inner,mm)==nr
 touched={q for q in rules}
 class_sizes=[sum(q in touched for q in C)for C in G]
 result={"source_cp_sha":sha256(cp).hexdigest(),"embedded_inner_sha":sha256(inner).hexdigest(),"base_abi_sha":sha256(abi).hexdigest(),"states_including_BOS":machine.Q,"output_classes_including_BOS":len(G),"active":len(rules),"BOS_active":machine.K in rules,"positive_classes":sum(x>0 for x in class_sizes),"max_active_in_any_output_class":max(class_sizes),"source_bytes":len(cp),"source_extension":len(cp)-len(inner),"arms":dec,"best_mode":meta["mode"],"best_bytes":len(wire),"saved_bytes":len(cp)-len(wire),"best_sha256":sha256(wire).hexdigest(),"extension_hex":wire[8+len(inner):].hex(),"compile_seconds":compile_time,"encode_seconds":enc_time,"renumbering_same_wire":True,"word_dictionary_bytes":meta["dictionary_bytes"],"scope":"source-only exact all-q law; no raw/transfer or quality change"}
 return result,wire

if __name__=="__main__":
 cp=Path(sys.argv[1]).read_bytes();abi=Path(sys.argv[2]).read_bytes()
 r,w=report(cp,abi)
 if len(sys.argv)>3:Path(sys.argv[3]).write_bytes(w)
 print(json.dumps(r,sort_keys=True))
