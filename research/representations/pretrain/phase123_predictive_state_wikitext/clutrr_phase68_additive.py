"""CLA1 low-bit sparse additive lexical count-register head.
Raw causal story/query features, positive categorical dyadic logits,
actual code-paid exact integer accepted edits. No external labels,
kinship dictionary, corpus loading on import, or gradient descent."""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import gcd
from functools import reduce,lru_cache
from pathlib import Path
from time import perf_counter
import numpy as np,hashlib,json,resource
from clutrr_phase68_schema import Schema,WORD
from clutrr_phase68_heads import contexts
from clutrr_phase68_compact import bankwire,bankread,rowwire,treeread
from raw_record_schema import field,readfield
from raw_lexical_odds import put,get
from raw_semantic_launch_world import wire as ns_wire
from binary_composition_learning import reduced
from ctw_mdl import log2int,Refuse

def ul(x):return len(put(int(x)))
def zig(x):return 2*x if x>=0 else -2*x-1
def unzig(x):return x//2 if not x%2 else -(x+1)//2
def lexical(S,w,q):
 """All declared causal feature families, exact integer multiplicity.
 Both count and presence activation can be learned by actual code.
 No known relation vocabulary, no future answer or target ID."""
 A=Counter()
 def words(prefix,v):
  for x in v:A[prefix+x.lower()]+=1
 words(b'G',WORD.findall(w));words(b'Q',WORD.findall(q))
 P,depth=S.parse(w,q)
 if P:
  A[b'L']+=sum(len(p)for p in P);A[b'M']+=len(P)
  for p in P:
   for j,(d,Z)in enumerate(p):
    pos=1 if j==0 else 2 if j==len(p)-1 else 3
    for h,V in enumerate(Z):
     for x in V:
      A[b'B'+x]+=1;A[b'D'+bytes([d])+x]+=1;A[b'Z'+bytes([h])+x]+=1
      A[b'P'+bytes([0,d,h])+x]+=1;A[b'P'+bytes([pos,d,h])+x]+=1
 return {k:v for f,n in A.items()if n for k,v in ((b'\0'+f,n),(b'\1'+f,1))}

def vector(w):
 S=[(i,x)for i,x in enumerate(w)if x]
 A=b'\0'+b''.join(put(zig(x))for x in w);B=b'\1'+put(len(S))+b''.join(put(i)+put(zig(x))for i,x in S)
 return min((A,B),key=lambda x:(len(x),x))

@lru_cache(maxsize=None)
def canon(w):
 """Minimum physical dense/sparse row code across all integer common
 exponent shifts. Candidate starts of every code-length plateau.
 Deterministic first shift tie; no unseen data involved."""
 lo=min(w);hi=max(w);r=hi-lo;K={lo,hi};V=set(w)
 for a in V:K.update((a,a+1))
 t=64
 while t<=r+1:
  for a in V:K.update((a-t+1,a+t+1))
  t*=128
 best=None
 for k in sorted(x for x in K if lo<=x<=hi):
  q=tuple(x-k for x in w);v=vector(q);s=(len(v),k)
  if best is None or s<best[0]:best=s,q,v
 return best[1],best[2]

def decode_vec(z,p,C):
 a=p;m=z[p];p+=1;R=[0]*C
 if m==0:
  for j in range(C):v,p=get(z,p);R[j]=unzig(v)
 elif m==1:
  n,p=get(z,p);last=-1
  for _ in range(n):
   j,p=get(z,p);v,p=get(z,p)
   if not last<j<C or not v:raise ValueError('sparse signed weight ABI')
   R[j]=unzig(v);last=j
 else:raise ValueError('signed vector mode')
 w,V=canon(tuple(R))
 if tuple(R)!=w or z[a:p]!=V:raise ValueError('canonical logit gauge/row')
 return w,p

@dataclass(frozen=True)
class Head:
 base:bytes
 schema:Schema
 A:tuple
 tickets:tuple
 rows:dict
 gate:tuple
 def wire(self):
  C=len(self.A);b=reduced(self.tickets)
  if len(b)!=C or min(b)<=0 or any(not a for a in self.A)or len(set(self.A))!=C or any(type(x)is not int or x<=0 for x in self.gate):raise ValueError('proper positive head')
  z=bytearray(b'CLA1'+field(self.base)+field(self.schema.wire())+field(bankwire(self.A))+field(rowwire(tuple(x-1 for x in b)))+put(len(self.rows)))
  for f,w in sorted(self.rows.items()):
   if not f or f[0]not in (0,1)or len(w)!=C or any(type(x)is not int for x in w)or min(w)==max(w):raise ValueError('active feature row')
   W,R=canon(tuple(w));z+=field(f)+R
  z+=put(self.gate[0])+put(self.gate[1]);return bytes(z)
 @classmethod
 def read(cls,z):
  if z[:4]!=b'CLA1':raise ValueError('magic')
  B,p=readfield(z,4);s,p=readfield(z,p);a,p=readfield(z,p);A=bankread(a);q,p=readfield(z,p);T,k=treeread(q,0,len(A))
  if k!=len(q)or T[0]!=0:raise ValueError('base ticket row')
  b=tuple(x+1 for x in T[1]);n,p=get(z,p);R={};last=None
  for _ in range(n):
   f,p=readfield(z,p);w,p=decode_vec(z,p,len(A))
   if last is not None and f<=last or min(w)==max(w):raise ValueError('canonical feature order')
   R[f]=w;last=f
  a,p=get(z,p);c,p=get(z,p);X=cls(B,Schema.read(s),A,b,R,(a,c))
  if p!=len(z)or X.wire()!=z:raise ValueError('actual CLA1 wire')
  return X
 def logits(self,F0):
  E=[0]*len(self.A)
  for f,w in self.rows.items():
   x=F0.get(f,0)
   if x:
    for j,v in enumerate(w):E[j]+=x*v
  return tuple(E)
 def predict(self,F0):
  z,_=masses(self.logits(F0),self.tickets);d=sum(z);return tuple(F(x,d)for x in z)
 def laws(self,rawctx):return [self.predict(lexical(self.schema,w,q))for w,q in rawctx]
 def replace(self,f,w):
  R=dict(self.rows);w,_=canon(tuple(w))
  if min(w)==max(w):R.pop(f,None)
  else:R[f]=w
  return Head(self.base,self.schema,self.A,self.tickets,R,self.gate)

def masses(e,b):
 m=min(map(int,e));x=tuple(int(q)<<int(v-m)for q,v in zip(b,e));return x,m
def target_interval(n,d):
 k=(d-1).bit_length()-(n-1).bit_length()
 # exact ceil(log2(d/n)); compare shifted integers.
 k=max(0,k)
 while n<<k<d:k+=1
 while k and n<<(k-1)>=d:k-=1
 return k

def factor_bag(x):
 R=Counter();t=0
 for a,e in x.items():
  if not e or a==1:continue
  if a<1:raise ValueError('positive exact integer factors')
  k=(a&-a).bit_length()-1;t+=e*k;a>>=k
  if a>1:R[a]+=e
 if t:R[2]+=t
 return Counter({n:e for n,e in R.items()if e})
def subbag(A,B):
 R=Counter(A)
 for n,e in B.items():R[n]-=e
 return factor_bag(R)
def balanced_product(A):
 if not A:return 1
 while len(A)>1:A=[A[i]*A[i+1]if i+1<len(A)else A[i]for i in range(0,len(A),2)]
 return A[0]
def products(R,cap=None,deadline=float('inf')):
 R=factor_bag(R);bits=sum(abs(c)*n.bit_length()for n,c in R.items())
 if cap is not None and bits>cap:raise Refuse('named exact product limb cap')
 if perf_counter()>=deadline:raise Refuse('exact product deadline')
 P=balanced_product([pow(n,c)for n,c in R.items()if c>0]);Q=balanced_product([pow(n,-c)for n,c in R.items()if c<0]);return P,Q
def sign(R,cap=None,deadline=float('inf')):
 P,Q=products(R,cap,deadline);return (P>Q)-(P<Q)
def loginterval(R,cap=None,deadline=float('inf'),p=32):
 P,Q=products(R,cap,deadline);S=1<<p
 def b(n):
  # p+2 top bits suffice for <1 tick extra log truncation.
  L=p+2;k=max(0,n.bit_length()-L);a=n>>k;l,_=log2int(a,p);_,h=log2int(a+(int(bool(n-(a<<k)))if k else 0),p);return l+k*S,h+k*S
 a,b0=b(P);c,d=b(Q);return F(a-d,S),F(b0-c,S)
def rowfee(M,f,w):
 w,z=canon(tuple(w));old=M.rows.get(f);oldn=0 if old is None else len(field(f))+len(canon(old)[1]);newn=0 if min(w)==max(w)else len(field(f))+len(z);N=len(M.rows);K=N+int(bool(newn))-int(bool(oldn));return newn-oldn+ul(K)-ul(N)
def min_birth_fee(M,f):
 C=len(M.A);n=min(len(canon(tuple(int(i==j)for i in range(C)))[1])for j in range(C));return len(field(f))+n+ul(len(M.rows)+1)-ul(len(M.rows))

def exact_row_bag(E,oldm,Y,I,x,w0,w1,b,fee):
 R=Counter({2:-8*fee});d=tuple(a-c for a,c in zip(w1,w0))
 for i,k in zip(I,x):
  i=int(i);k=int(k);a,m=oldm[i];q,n=masses(tuple(int(e)+k*v for e,v in zip(E[i],d)),b);R[sum(a)]+=1;R[sum(q)]-=1;R[2]+=k*d[int(Y[i])]+m-n
 return factor_bag(R)

class Coordinate:
 """Exact all-use integer concave coordinate, all actual fee plateaus
 within the declared relative exponent spread tier. No brute likelihood
 scan across every exponent; only exact adjacent sign + code plateaus."""
 def __init__(self,M,f,y,I,x,E,oldm,Y,spread):
  self.M=M;self.f=f;self.y=y;self.w=M.rows.get(f,(0,)*len(M.A));self.v=self.w[y];others=self.w[:y]+self.w[y+1:];self.lo=max(others)-spread;self.hi=min(others)+spread;self.C=Counter()
  for i,k in zip(I,x):
   i=int(i);a,m=oldm[i];B=a[y];A=sum(a)-B;self.C[A,B,int(k),int(Y[i]==y)]+=1
  self.cache={}
 def bag(self,t):
  if t in self.cache:return self.cache[t]
  R=Counter();v=t-self.v
  for (A,B,x,y),n in self.C.items():
   d=v*x;z=(A<<max(0,-d))+(B<<max(0,d));R[A+B]+=n;R[z]-=n;R[2]+=n*(d*y+max(0,-d))
  Q=factor_bag(R);self.cache[t]=Q;return Q
 def row(self,t):
  w=list(self.w);w[self.y]=t;return canon(tuple(w))[0]
 def solve(self,cap,deadline,byte_cap=None):
  a,b=self.lo,self.hi;n=0;oldwire=len(self.M.wire())
  while a<b:
   t=(a+b)//2;c=sign(subbag(self.bag(t+1),self.bag(t)),cap,deadline);n+=1
   if c>0:a=t+1
   else:b=t
  optimum=a;P=[];start=self.lo;fee=rowfee(self.M,self.f,self.row(start))
  for t in range(start+1,self.hi+1):
   if perf_counter()>=deadline:raise Refuse('coordinate fee plateau deadline')
   x=rowfee(self.M,self.f,self.row(t))
   if x!=fee:P.append((start,t-1,fee));start=t;fee=x
  P.append((start,self.hi,fee));best=self.v;R=Counter();cost=0
  for l,h,c in P:
   if byte_cap is not None and oldwire+c>byte_cap:continue
   t=min(max(optimum,l),h);Q=self.bag(t).copy();Q[2]-=8*c;Q=factor_bag(Q);sg=sign(subbag(Q,R),cap,deadline);n+=1
   if sg>0 or(sg==0 and c<cost):best=t;R=Q;cost=c
  return self.row(best),R,dict(raw_optimum=optimum,fee_plateaus=len(P),exact_signs=n,domain=(self.lo,self.hi),exact_coordinate=True)

def fp_state(E,b,Y):
 L=E.astype(float)+np.log2(np.asarray(b,dtype=float))[None,:];D=np.logaddexp2.reduce(L,axis=1);C=L.shape[1];A=np.empty_like(L)
 for y in range(C):A[:,y]=np.logaddexp2.reduce(np.delete(L,y,axis=1),axis=1)
 T=np.eye(C)[Y];return L,D,A,T

def fp_feature(M,f,I,x,L,D,A,T,spread,byte_cap,oldwire):
 """FP approximate all coordinate unpriced maxima, actual code
 ranking. Joint row proposal derived from all directions and local
 concavity scale. Never authority for exact acceptance."""
 C=L.shape[1];w=np.array(M.rows.get(f,(0,)*C),dtype=np.int64);X=x[:,None].astype(float);B=L[I];O=A[I];Y=T[I];target=np.sum(X*Y,axis=0);oldD=D[I];lo=np.array([max(np.delete(w,y))-spread for y in range(C)],dtype=np.int64);hi=np.array([min(np.delete(w,y))+spread for y in range(C)],dtype=np.int64)
 a=lo.copy();b=hi.copy()
 while np.any(a<b):
  m=(a+b)//2;d=(m-w)[None,:]*X;z=target-np.sum(np.logaddexp2(O,B+d+X)-np.logaddexp2(O,B+d),axis=0);v=(z>0)&(a<b);a=np.where(v,m+1,a);b=np.where((~v)&(a<b),m,b)
 t=a;best=None
 def offer(v,kind,y=None,gain=None):
  nonlocal best
  w1=canon(tuple(map(int,v)))[0];c=rowfee(M,f,w1)
  if byte_cap is not None and oldwire+c>byte_cap:return
  if w1==tuple(w):return
  if gain is None:
   d=X*(np.asarray(w1)-w);gain=float(np.sum(np.sum(d*Y,axis=1)-(np.logaddexp2.reduce(B+d,axis=1)-oldD)))
  r=gain-8*c;k=(r,-c,tuple(-abs(x)for x in w1))
  if best is None or k>best[0]:best=k,w1,kind,y
 # Approximate unpriced maxima and native one-byte ULEB edges;
 # exact paid plateau optimizer runs only for chosen coordinate.
 for U in (t,np.minimum(np.maximum(t,-64),63)):
  U=np.minimum(np.maximum(U,lo),hi);d=(U-w)[None,:]*X;gain=(U-w)*target-np.sum(np.logaddexp2(O,B+d)-oldD[:,None],axis=0)
  for y,v in enumerate(U):
   if v==w[y]:continue
   z=w.copy();z[y]=v;offer(z,'coordinate',y,float(gain[y]))
 # Multiclass reserve sharing; normalize spread to physical tier.
 lo0=int(t.min());r=int(t.max())-lo0
 v=t.copy()if r<=spread else np.array([(2*(int(z)-lo0)*spread+r)//(2*r)for z in t],dtype=np.int64)
 offer(v,'row block')
 d0=v-w;Z=X*d0;P=np.exp2(B-oldD[:,None]);g=float(np.sum(Z*Y)-np.sum(Z*P));h=float(np.log(2)*np.sum(np.sum(P*Z*Z,axis=1)-np.sum(P*Z,axis=1)**2))
 if g>0 and h>0:
  s=min(1.,g/h);u=np.floor(w+s*d0+.5).astype(np.int64)
  if max(u)-min(u)<=spread:offer(u,'row block scaled')
 return best

def compile_features(raw,S,Z,deadline=float('inf')):
 t=perf_counter();F0=[];P=defaultdict(list);maxsum=0
 for i,w,q in Z:
  if perf_counter()>=deadline:raise Refuse('actual feature compile deadline')
  a=lexical(S,w,q);F0.append(a);maxsum=max(maxsum,sum(a.values()))
  for f,x in a.items():P[f].append((len(F0)-1,x))
 # Exact observed column quotient, select cheapest actual feature
 # record. Unseen feature behavior NOT identified/equal.
 Q={}
 for f,V in P.items():
  key=tuple(V);a=Q.get(key)
  if a is None or (len(field(f)),f)<(len(field(a)),a):Q[key]=f
 R={f:(np.array([i for i,x in V],dtype=np.int32),np.array([x for i,x in V],dtype=np.int64))for V,f in Q.items()}
 return F0,R,dict(features_raw=len(P),distinct_FIT_columns=len(R),nonzeros=sum(len(i)for i,x in R.values()),maximum_row_count_sum=maxsum,seconds=perf_counter()-t)

def table(raw,Z,M,F0):
 R=[];matches=0
 for(i,w,q),f in zip(Z,F0):
  if i>=len(raw):continue
  T=Counter();v=M.predict(f)
  for a,p in zip(M.A,v):
   k=min(len(a),len(raw)-i)
   if k and raw[i:i+k]==a[:k]:T[k,int(k<len(a))]+=p
  R.append((i,T));matches+=bool(T)
 return ns_wire(R),matches

def score_model(M,Y,F0,cap,deadline):
 E=np.array([M.logits(f)for f in F0],dtype=np.int64);R=Counter();m=[]
 for i,e in enumerate(E):
  a,n=masses(e,M.tickets);m.append((a,n));R[a[int(Y[i])]]+=1;R[sum(a)]-=1
 raw=factor_bag(R);R[2]-=8*len(M.wire());return E,m,raw,factor_bag(R)


def choose_base(B,S,A,Y,gate,cap,deadline):
 C=len(A);c=np.bincount(Y,minlength=C);b=tuple(2*int(n)+1 for n in c);V=[]
 for k in range(max(b).bit_length()+1):
  D=1<<k;v=reduced(tuple(max(1,(2*x+D)//(2*D))for x in b));M=Head(B,S,A,v,{},gate);R=Counter({2:-8*len(M.wire())});R[sum(v)]-=len(Y)
  for n,x in zip(c,v):R[x]+=int(n)
  V.append((M,factor_bag(R)))
 best=V[0]
 for X,R in V[1:]:
  if sign(subbag(R,best[1]),cap,deadline)>0:best=X,R
 return best[0],len(V)

def fit(raw,S,B,seconds,gate,matched_cap,deadline=None):
 t=perf_counter();end=t+seconds if deadline is None else deadline;Z=list(contexts(raw));A=tuple(sorted({r.split(b'\n')[-1]+b'\n\n'for r in raw.split(b'\n\n')if r}));Y=[]
 for i,w,q in Z:
  j=[k for k,a in enumerate(A)if raw.startswith(a,i)]
  if len(j)!=1:raise ValueError('raw FIT unique observed spelling')
  Y.append(j[0])
 Y=np.array(Y,dtype=np.int32);C=len(A)
 if C<2:raise Refuse('nontrivial output alphabet')
 F0,P,Fmeta=compile_features(raw,S,Z,end)
 spread=127 # relative difference representable by a common signed-byte gauge
 if spread*Fmeta['maximum_row_count_sum']>=1<<62:raise Refuse('int64 exponent bound')
 # Actual available RAM half reserved for other lanes/system. This
 # is named exact factor payload, not total physical RSS cap.
 avail=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024
 cap_bits=avail*4
 M,nbase=choose_base(B,S,A,Y,gate,cap_bits,end);origin=M
 a=perf_counter();E,oldm,raw0,paid0=score_model(M,Y,F0,cap_bits,end);base_table=table(raw,Z,M,F0);base_export=perf_counter()-a
 baseN=loginterval(subbag(Counter(),raw0),cap_bits,end)
 if len(M.wire())>matched_cap:raise Refuse('matched byte cap below positive base')
 current_cap=matched_cap;matched=None;history=[];rounds=[];reserve=2*base_export;last_verify=0.;complete=False;reason='deadline'
 # Keep exact all-use rows and integer masses, not teacher-side label
 # information at inference. Each accepted update exact full conditional
 # likelihood ratio and physical code difference.
 while perf_counter()<end-reserve-last_verify:
  t0=perf_counter();oldwire=len(M.wire());L,D,O,T=fp_state(E,M.tickets,Y)
  loss0=[target_interval(a[int(Y[i])],sum(a))for i,(a,m)in enumerate(oldm)]
  if len(loss0)*max(loss0,default=0)>=(1<<63):raise Refuse('safe integer birth sum width')
  lossceil=np.array(loss0,dtype=np.int64)
  feeunit=min(len(canon(tuple(int(i==j)for i in range(C)))[1])for j in range(C));N=len(M.rows);U=[];pruned=0
  for f,(I,x) in P.items():
   u=int(lossceil[I].sum())
   if f not in M.rows:
    fee=len(field(f))+feeunit+ul(N+1)-ul(N)
    if u<=8*fee or(current_cap is not None and oldwire+fee>current_cap):pruned+=1;continue
    u-=8*fee
   else:
    u+=8*(len(field(f))+len(canon(M.rows[f])[1])+ul(N)-ul(N-1))
   U.append((u,f))
  U.sort(key=lambda z:(-z[0],z[1]));V=[];scanned=0
  # Actual safe integer upper only excludes one-feature births at
  # fixed current other rows. FP ordering and incomplete scan are
  # proposals, not global exclusion.
  for u,f in U:
   if perf_counter()>=end-reserve-last_verify:break
   I,x=P[f];q=fp_feature(M,f,I,x,L,D,O,T,spread,current_cap,oldwire);scanned+=1
   if q is not None:V.append((q[0][0],f,q[1],q[2],q[3]))
  V.sort(key=lambda z:(-z[0],z[1],z[2]));accepted=False;attempts=0;refusals=0;scan_seconds=perf_counter()-t0
  # Every ranked candidate strict exact; no arbitrary top-k. On
  # positive FP rank test, all-use selected coordinate exact optimum
  # over actual fee plateaus; row block exact complete score.
  for fp,f,w,kind,y in V:
   if perf_counter()>=end-reserve:break
   if fp<=0 and attempts and not accepted:break
   v=M.rows.get(f,(0,)*C);I,x=P[f];a=perf_counter();info={}
   try:
    if kind=='coordinate':
     Q=Coordinate(M,f,y,I,x,E,oldm,Y,spread);w,R,info=Q.solve(cap_bits,end-reserve,current_cap)
    else:
     R=exact_row_bag(E,oldm,Y,I,x,v,w,M.tickets,rowfee(M,f,w))
    n=sign(R,cap_bits,end-reserve);attempts+=1
   except Refuse:
    refusals+=1;break
   last_verify=max(last_verify,perf_counter()-a)
   if n<=0:continue
   X=M.replace(f,w);fee=len(X.wire())-oldwire
   if fee!=rowfee(M,f,w)or(current_cap is not None and len(X.wire())>current_cap):raise AssertionError('exact whole wire fee oracle')
   # Independently rebuild actual row ratio, including gauge shifts;
   # compact coordinate formula must equal actual deployed candidate.
   R2=exact_row_bag(E,oldm,Y,I,x,v,w,M.tickets,fee)
   if sign(subbag(R,R2),cap_bits,end-reserve)!=0:raise AssertionError('exact coordinate deployed ratio')
   delta=np.asarray(w,dtype=np.int64)-np.asarray(v,dtype=np.int64);E[I]+=x[:,None]*delta[None,:]
   for i in I:oldm[int(i)]=masses(E[int(i)],M.tickets)
   M=X;accepted=True;last_verify=max(last_verify,perf_counter()-a)
   history.append(dict(stage=len(history)+1,phase='matched'if current_cap is not None else'expanded',kind=kind,actual_bytes=len(X.wire()),fee_bytes=fee,feature_bytes=len(f),affected=len(I),exact_paid_sign=n,fp_proposal_paid_bits=fp,exact_coordinate=info,seconds=perf_counter()-t))
   break
  rounds.append(dict(round=len(rounds)+1,phase='matched'if current_cap is not None else'expanded',safe_single_birth_pruned=pruned,admitted=len(U),scanned=scanned,proposals=len(V),verified=attempts,refusals=refusals,accepted=accepted,scan_seconds=scan_seconds,seconds=perf_counter()-t0))
  canon.cache_clear() # actual scan lifetime, no persistent unpriced cache
  if not accepted:
   if current_cap is not None:
    matched=M;current_cap=None
    if scanned<len(U)or perf_counter()>=end-reserve-last_verify:reason='matched search deadline';break
    continue
   complete=scanned==len(U)and not refusals;reason='no strict accepted offered proposal'if complete else'partial resource';break
 if matched is None:matched=M
 # Actual decoded CP replay and NSL serialization both charged.
 # If the atomic final operation exceeds soft budget, report.
 arms={};models=(('matched',matched),('selected',M))if matched.wire()!=M.wire()else(('matched',matched),)
 for kind,X in models:
  W=X.wire();Y0=Head.read(W);_,_,raw1,pay=score_model(Y0,Y,F0,cap_bits,float('inf'));NLL=loginterval(subbag(Counter(),raw1),cap_bits,float('inf'));G=loginterval(subbag(pay,paid0),cap_bits,float('inf'));T,matched0=table(raw,Z,Y0,F0)
  z='clutrr_phase68_additive_'+kind
  Path(z+'.bin').write_bytes(W);Path(z+'.nsl').write_bytes(T)
  arms[kind]=dict(path=z+'.bin',nsl=z+'.nsl',sha=hashlib.sha256(W).hexdigest(),nsl_sha=hashlib.sha256(T).hexdigest(),actual_bytes=len(W),conditional_nll_exact=[str(a)for a in NLL],conditional_nll_display=[float(a)for a in NLL],paid_gain_vs_own_base_exact=[str(a)for a in G],paid_gain_vs_own_base_display=[float(a)for a in G],strict_gain_vs_base=sign(subbag(pay,paid0),cap_bits,float('inf')),active_features=len(Y0.rows),nonzero_weights=sum(sum(bool(x)for x in w)for w in Y0.rows.values()),max_relative_weight_span=max((max(w)-min(w)for w in Y0.rows.values()),default=0),matched=matched0,gate=gate,seconds=perf_counter()-t)
 if 'selected'not in arms:arms['selected']=arms['matched']
 return dict(scope='FIT-only direct sparse additive causal lexical count/presence registers, positive normalized dyadic law; exact conditional all-use accepted edits, full raw native score external; finite one-row proposal, no global optimum',records=len(Z),output_classes=C,feature=Fmeta,base_candidates=nbase,base_bytes=len(origin.wire()),base_nll_exact=[str(a)for a in baseN],base_nll_display=[float(a)for a in baseN],matched_cap=matched_cap,gate=gate,relative_spread=spread,history=history,rounds=rounds,offered_scan_complete=complete,reason=reason,arms=arms,named_product_bits_cap=cap_bits,base_export_seconds=base_export,seconds=perf_counter()-t,deadline_overrun=max(0.,perf_counter()-end),peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def main():
 t=perf_counter();seconds=83.846;R=Path('clutrr_phase68_fit.raw').read_bytes();s=Path('clutrr_phase68_schema.bin').read_bytes();b=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();H=tuple(hashlib.sha256(x).hexdigest()for x in (R,s,b))
 if H!=('88e6b46a18ba624d3f36f5d131901e3f35f057a93b4d0ca951cc3121981d8dd6','cf5c715343a88861ef3c0fff3e2e1f89e2c31c61506eaaf6073d2c482238e805','43ff66f6aba496765393a8786a12168d913888713dac3662cf36fc7145702e14'):raise ValueError('authorized immutable FIT provenance')
 J=fit(R,Schema.read(s),b,seconds,(1,16383),322,deadline=t+seconds);J.update(source_sha=H,total_seconds=perf_counter()-t)
 Path('clutrr_phase68_additive_result.json').write_text(json.dumps(J,sort_keys=True,indent=2));print(json.dumps({k:J[k]for k in ('records','output_classes','feature','base_bytes','arms','reason','seconds','total_seconds','peak_KiB')},sort_keys=True))
if __name__=='__main__':main()

