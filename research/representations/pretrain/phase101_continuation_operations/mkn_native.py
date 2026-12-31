"""Selected-context interpolated Kneser--Ney with actual portable count code.
No official validation I/O. Static contexts and causal nearest suffix only.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from functools import reduce
from math import gcd,lcm
from time import perf_counter
import ctypes as C
import zlib
from pathlib import Path
import numpy as np
from raw_lexical_odds import put,get
from frozen_context_native import InRow,Weight,Score,U,Z,score_dict
from semantic_shared_renewal_io import structure,Unresolved
UI=C.c_uint32
class CountStats(C.Structure):
 _fields_=[(k,U)for k in ("bytes","docs","fit_bytes","fit_docs","contexts","nodes","edges","matches","fit_matches","leaf_pairs_fit","leaf_pairs_cal","named","dense_bytes")]+[(k,C.c_double)for k in ("prepare","scan","total")]
class InLaw(C.Structure):_fields_=[(k,U)for k in ("parent","wo","wn","lambda")]
assert C.sizeof(CountStats)==128 and C.sizeof(InLaw)==32
V=256;MAXU=(1<<64)-1
# modes: dual exact top selected raw / continuation suffix; compact raw
# leaves, continuation internal; all-raw interpolated control.
DUAL,COMPACT,RAW=0,1,2
MKN,ABS,WB=0,1,2
def topo(keys):
 keys=tuple(keys)
 if keys!=tuple(sorted(set(keys),key=lambda c:(len(c),c)))or any(type(c)is not bytes for c in keys):raise ValueError("canonical context dictionary")
 ids={c:i for i,c in enumerate(keys)}
 parent=tuple(next((ids[c[-j:]if j else b""]for j in range(len(c)-1,-1,-1)if (c[-j:]if j else b"")in ids),-1)for c in keys)
 child=[0]*len(keys)
 for i,p in enumerate(parent):
  if p>=i:raise ValueError("suffix topology")
  if p>=0:child[p]+=1
 return parent,tuple(child)
def slots(keys,mode):
 p,ch=topo(keys);out=[]
 if mode not in (DUAL,COMPACT,RAW):raise ValueError("count architecture")
 nonempty=any(keys)
 for j,c in enumerate(keys):
  # Standard continuation unigram when longer contexts exist.
  if mode!=RAW and not c and nonempty:out.append((j,1))
  elif mode==DUAL:
   if ch[j]:out.append((j,1))
   out.append((j,0))
  elif mode==COMPACT:out.append((j,int(bool(ch[j]))))
  else:out.append((j,0))
 return tuple(out)
def packed(values,w):
 if not w:return b""
 a=0
 for i,x in enumerate(values):
  if not 0<=x<1<<w:raise ValueError("count bit width")
  a|=x<<(w*i)
 return a.to_bytes((len(values)*w+7)//8,"little")
def readpacked(b,p,k,w):
 n=(k*w+7)//8
 if p+n>len(b):raise ValueError("truncated bit counts")
 z=int.from_bytes(b[p:p+n],"little")
 if z>>(k*w):raise ValueError("nonzero count padding")
 mask=(1<<w)-1
 return tuple(((z>>(w*j))&mask)+1 for j in range(k)),p+n
def rowwire(row):
 if not row:return b"\0"
 ids=bytes(y for y,c in row);c=tuple(c for y,c in row);k=len(row);w=(max(c)-1).bit_length();v=packed(tuple(x-1 for x in c),w)
 mask=sum(1<<y for y in ids).to_bytes(32,"little")
 A=b"\1"+put(k)+put(w)+ids+v
 B=b"\2"+put(w)+mask+v
 D=b"\3"+put(k)+b"".join(bytes((y,))+put(x)for y,x in row)
 return min((A,B,D),key=lambda x:(len(x),x))
def rowread(b,p):
 if p>=len(b):raise ValueError("truncated count row")
 tag=b[p];p+=1
 if tag==0:return (),p
 if tag==3:
  k,p=get(b,p);r=[]
  for _ in range(k):
   if p>=len(b):raise ValueError("truncated sparse count")
   y=b[p];x,p=get(b,p+1);r.append((y,x))
  return tuple(r),p
 if tag==1:
  k,p=get(b,p);w,p=get(b,p);ids=b[p:p+k];p+=k
  if len(ids)!=k:raise ValueError("truncated count support")
 elif tag==2:
  w,p=get(b,p)
  if p+32>len(b):raise ValueError("truncated count mask")
  mask=int.from_bytes(b[p:p+32],"little");p+=32;ids=tuple(y for y in range(256)if mask>>y&1);k=len(ids)
 else:raise ValueError("count row tag")
 if not 0<k<=256 or w>32:raise ValueError("count row width")
 c,p=readpacked(b,p,k,w);return tuple(zip(ids,c)),p
@dataclass(frozen=True)
class Model:
 keys:tuple
 mode:int
 method:int
 rows:tuple
 def __post_init__(self):
  s=slots(self.keys,self.mode)
  if self.method not in (MKN,ABS,WB)or len(s)!=len(self.rows):raise ValueError("MKN physical rows")
  for r in self.rows:
   if r!=tuple(sorted(r))or len(dict(r))!=len(r)or any(type(y)is not int or not 0<=y<256 or type(c)is not int or not 0<c<1<<32 for y,c in r):raise ValueError("canonical integer count rows")
 def plain(self):
  return b"MKN1"+bytes((self.mode,self.method))+put(len(self.keys))+b"".join(put(len(c))+c for c in self.keys)+b"".join(map(rowwire,self.rows))
 def wire(self):
  z=self.plain();return min((b"\0"+z,b"\1"+zlib.compress(z,9)),key=lambda x:(len(x),x))
 @classmethod
 def read(cls,cp):
  cp=bytes(cp)
  if not cp or cp[0]not in (0,1):raise ValueError("MKN compression tag")
  b=cp[1:]if cp[0]==0 else zlib.decompress(cp[1:])
  if len(b)<6 or b[:4]!=b"MKN1":raise ValueError("MKN tag")
  mode,method=b[4:6];n,p=get(b,6);keys=[]
  for _ in range(n):
   k,p=get(b,p);c=b[p:p+k];p+=k
   if len(c)!=k:raise ValueError("truncated context")
   keys.append(c)
  keys=tuple(keys);rows=[]
  for _ in slots(keys,mode):
   r,p=rowread(b,p);rows.append(r)
  if p!=len(b):raise ValueError("trailing MKN bytes")
  m=cls(keys,mode,method,tuple(rows))
  if m.plain()!=b:raise ValueError("noncanonical MKN count wire")
  return m
def quantized(C0,width):
 C0=np.asarray(C0,dtype=np.uint32);m=C0.max(axis=1,initial=0);shift=np.array([max(0,int(x).bit_length()-width)for x in m],dtype=np.uint32)
 return np.right_shift(C0,shift[:,None])
def sparse_rows(C0):
 i,y=np.nonzero(C0);z=C0[i,y];off=np.searchsorted(i,np.arange(len(C0)+1))
 return tuple(tuple(zip(y[a:b].tolist(),z[a:b].tolist()))for a,b in zip(off,off[1:]))
def from_counts(keys,mode,method,raw,cont,width):
 a=sparse_rows(quantized(raw,width));b=sparse_rows(quantized(cont,width));ss=slots(keys,mode)
 return Model(tuple(keys),mode,method,tuple((b if k else a)[j]for j,k in ss))
def spectrum(row):
 out=[0]*4
 for y,c in row:
  if c<=4:out[c-1]+=1
 return out
def estimates(v,absolute=False):
 n1,n2,n3,n4=v
 if not n1 or not n2:return None
 Y=F(n1,n1+2*n2)
 if absolute:return (Y,Y,Y)
 D=(Y,F(2)-3*Y*F(n3,n2)if n3 else None,F(3)-4*Y*F(n4,n3)if n3 and n4 else None)
 return tuple(d if d is not None and 0<d<r else Y for r,d in enumerate(D,1))
def discounts(M):
 S=slots(M.keys,M.mode);sp=defaultdict(lambda:[0]*4);pool=defaultdict(lambda:[0]*4);maxsum=defaultdict(int)
 for (j,k),r in zip(S,M.rows):
  g=(k,len(M.keys[j]));v=spectrum(r);maxsum[g]=max(maxsum[g],sum(x for y,x in r))
  for i,z in enumerate(v):sp[g][i]+=z;pool[k][i]+=z
 out={}
 for g,v in sp.items():
  k,_=g
  if M.method==WB:out[g]=None;continue
  d=estimates(v,M.method==ABS)or estimates(pool[k],M.method==ABS)
  if d is None:out[g]=None;continue
  q=lcm(*(x.denominator for x in d));n=max(1,maxsum[g])
  if q*n<=MAXU:dd=tuple(int(q*x)for x in d)
  else:
   # Largest dyadic denominator permitted by actual row-total word
   # width; nearest rational unit, strict positive proper discount.
   q=1<<((MAXU//n).bit_length()-1)
   if q<2:out[g]=None;continue
   dd=tuple(max(1,min(r*q-1,round(x*q)))for r,x in enumerate(d,1))
  if any(not 0<x<r*q for r,x in enumerate(dd,1)):raise ValueError("proper discount")
  out[g]=(q,dd)
 return out
def affine(M):
 ss=slots(M.keys,M.mode);p,ch=topo(M.keys);D=discounts(M);nodes=[];back=[0]*len(M.keys);direct=[0]*len(M.keys)
 for (j,k),r in zip(ss,M.rows):
  pa=back[p[j]]if p[j]>=0 else 0;d=D[(k,len(M.keys[j]))]
  if not r:leaf=pa
  else:
   if d is None:a=len(r);w=r
   else:
    q,dd=d;a=sum(dd[min(c,3)-1]for y,c in r);w=tuple((y,q*c-dd[min(c,3)-1])for y,c in r)
   g=reduce(gcd,(x for y,x in w),a);a//=g;w=tuple((y,x//g)for y,x in w)
   if not 0<a<=MAXU or any(not 0<x<=MAXU for y,x in w):raise Unresolved("MKN row integer word")
   nodes.append((pa,a,w));leaf=len(nodes)
  # Dual internal continuation slot is first, and remains backoff
  # when the following direct raw slot is installed.
  if M.mode!=DUAL or k==1 or not ch[j]:back[j]=leaf
  direct[j]=leaf
 return tuple(nodes),(0,*direct),D
class Exact:
 def __init__(self,M):
  self.M=M;self.nodes,self.ids,self.discounts=affine(M);self.keys={k:self.ids[j+1]for j,k in enumerate(M.keys)};self.depth=max(map(len,M.keys),default=0)
 def leaf(self,h):
  return next((self.keys[h[-k:]if k else b""]for k in range(min(len(h),self.depth),-1,-1)if (h[-k:]if k else b"")in self.keys),0)
 def prob(self,leaf,y):
  path=[]
  while leaf:
   p,a,r=self.nodes[leaf-1];path.append((a,r));leaf=p
  q=F(1,256)
  for a,r in reversed(path):q=(a*q+dict(r).get(y,0))/(a+sum(x for _,x in r))
  return q
 def law(self,h):
  j=self.leaf(h);return tuple(self.prob(j,y)for y in range(256))
class Native:
 def __init__(self,lib,memory,seconds=1e9):
  self.lib=C.CDLL(str(Path(lib).resolve()));self.memory=int(memory);self.seconds=float(seconds)
  for k,a in [
   ("mkn_collect",[Z,U,Z,U,Z,U,Z,U,U,Z,Z,Z,Z,Z,Z,U,C.c_double,C.c_int,C.c_int,Z]),
   ("mkn_score",[Z,U,Z,U,Z,U,Z,U,C.c_uint,U,C.c_double,Z])]:
   f=getattr(self.lib,k);f.restype=C.c_int;f.argtypes=a
 def collect(self,keys,raw,offsets,fit_docs,onlyleaf=False,route="auto"):
  t=perf_counter();topo(keys);raw=bytes(raw);N=len(raw);R=len(keys);off=tuple(map(int,offsets))
  if not off or off[0]or off[-1]!=N or any(a>b for a,b in zip(off,off[1:]))or not 0<=fit_docs<len(off):raise ValueError("MKN document framing")
  need=N+sum(map(len,keys))+40*R+8*len(off)+8*(R+1)*256+(0 if onlyleaf else 52*R*256)
  if N>=1<<32 or need>=self.memory:raise Unresolved("MKN collector payload")
  ctx=b"".join(keys);A=[];p=0
  for c in keys:A.append(InRow(p,len(c),0,0,1));p+=len(c)
  A=(InRow*R)(*A);D=(U*len(off))(*off)
  x=[None]*4 if onlyleaf else [np.zeros((R,256),dtype=d)for d in (np.uint32,np.uint32,np.uint16,np.uint16)]
  f=np.zeros((R+1,256),np.uint32);v=np.zeros_like(f);s=CountStats();ptr=lambda z:None if z is None else z.ctypes.data
  rc=self.lib.mkn_collect(C.c_char_p(ctx),len(ctx),A,R,C.c_char_p(raw),N,D,len(off)-1,fit_docs,*map(ptr,x),ptr(f),ptr(v),self.memory,self.seconds-(perf_counter()-t),{"auto":0,"sparse":1,"dense":2}[route],int(onlyleaf),C.byref(s))
  if rc:raise Unresolved(("MKN native counts",rc))
  if int(f.sum(dtype=np.uint64))!=off[fit_docs]or int(v.sum(dtype=np.uint64))!=N-off[fit_docs]:raise ValueError("MKN exact leaf count conservation")
  return (*x,f,v,dict(structure(s),full_seconds=perf_counter()-t))
 def score_graph(self,nodes,ids,hist,cpbytes,ticks=None):
  t=perf_counter();hist=np.asarray(hist)
  if hist.dtype!=np.uint32 or hist.shape!=(len(ids),256)or not hist.flags.c_contiguous:raise ValueError("MKN grouped count ABI")
  n=int(hist.sum(dtype=np.uint64));ticks=min(55,max(1,(max(1,n)*2-1).bit_length()+3))if ticks is None else int(ticks)
  A=[];W=[]
  for p,a,r in nodes:A.append(InLaw(p,len(W),len(r),a));W.extend(Weight(y,x)for y,x in r)
  A=(InLaw*len(A))(*A);W=(Weight*len(W))(*W);I=(UI*len(ids))(*ids);s=Score()
  rc=self.lib.mkn_score(A,len(A),W,len(W),I,len(ids)-1,hist.ctypes.data,cpbytes,ticks,self.memory,self.seconds-(perf_counter()-t),C.byref(s))
  if rc:raise Unresolved(("MKN exact grouped score",rc))
  z=score_dict(s);z["full_seconds"]=perf_counter()-t;z["raw_bits_interval"]=tuple(q/(1<<ticks)for q in z["raw_ticks"]);z["paid_bits_interval"]=tuple(q/(1<<ticks)for q in z["paid_ticks"])
  return z
 def score(self,M,hist,cpbytes=None,ticks=None):
  cpbytes=len(M.wire())if cpbytes is None else cpbytes
  a,b,d=affine(M);return self.score_graph(a,b,hist,cpbytes,ticks)

