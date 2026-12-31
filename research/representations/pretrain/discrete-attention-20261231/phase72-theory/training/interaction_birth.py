"""Exact code-aware dyadic logit interaction births.
Generic binary feature input, arbitrary positive categorical anchor.
No corpus, no main-effect heredity, no target-specific masks.
Use prior independently audited CLA integer factor/gauge machinery."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import combinations
from time import perf_counter
from clutrr_phase68_additive import canon,decode_vec,vector,ul,zig,put,get,field,readfield,factor_bag,subbag,products,sign,loginterval,target_interval,Refuse

def truth(mask):return tuple((mask>>i)&1 for i in range(4))
def coefficients(mask):
 a,b,c,d=truth(mask);return a,c-a,b-a,d-c-b+a # intercept,f,g,fg
MASKS=tuple(i for i in range(16)if coefficients(i)[3])
def activation(mask,a,b):return (mask>>(2*bool(a)+bool(b)))&1

@dataclass(frozen=True)
class Interaction:
 base:bytes
 C:int
 basekeys:tuple # actual immutable base feature key ABI, derived from base
 terms:dict # (f,g,truth mask)->canonical signed logit row
 def mode_wire(self,m):
  if not self.terms:return self.base
  T=sorted(self.terms);z=bytearray(b'IXA1'+field(self.base)+put(self.C)+bytes([m]))
  if m==1:
   A=tuple(sorted({x for f,g,h in T for x in(f,g)}-set(self.basekeys)));I={x:i for i,x in enumerate(self.basekeys+A)};z+=put(len(A))+b''.join(field(x)for x in A)
  z+=put(len(T))
  for f,g,h in T:
   w=self.terms[f,g,h]
   if not f or not g or not f<g or h not in MASKS or len(w)!=self.C or min(w)==max(w):raise ValueError('genuine active pair term')
   q,v=canon(tuple(w));z+=(field(f)+field(g)if m==0 else put(I[f])+put(I[g]))+bytes([h])+v
  return bytes(z)
 def wire(self):
  if len(set(self.basekeys))!=len(self.basekeys):raise ValueError('base key ABI')
  return min((self.mode_wire(0),self.mode_wire(1)),key=lambda z:(len(z),z))
 @classmethod
 def read(cls,z,base,C,basekeys=()):
  if z==base:return cls(base,C,tuple(basekeys),{})
  if z[:4]!=b'IXA1':raise ValueError('interaction magic')
  B,p=readfield(z,4);n,p=get(z,p);m=z[p];p+=1
  if B!=base or n!=C or m not in (0,1):raise ValueError('base binding')
  K=list(basekeys)
  if m==1:
   n,p=get(z,p)
   for _ in range(n):x,p=readfield(z,p);K.append(x)
   if len(set(K))!=len(K):raise ValueError('dictionary duplicate')
  n,p=get(z,p);T={}
  for _ in range(n):
   if m==0:f,p=readfield(z,p);g,p=readfield(z,p)
   else:i,p=get(z,p);j,p=get(z,p);f=K[i];g=K[j]
   h=z[p];p+=1;q,p=decode_vec(z,p,C);k=f,g,h
   if k in T:raise ValueError('duplicate term')
   T[k]=q
  M=cls(base,C,tuple(basekeys),T)
  if p!=len(z)or M.wire()!=z:raise ValueError('actual canonical IXA1')
  return M
 def edit(self,key,w):
  R=dict(self.terms);q,v=canon(tuple(w))
  if min(q)==max(q):R.pop(key,None)
  else:R[key]=q
  return Interaction(self.base,self.C,self.basekeys,R)
 def logits(self,F0):
  A=[0]*self.C
  for(f,g,h),w in self.terms.items():
   if activation(h,F0.get(f,0),F0.get(g,0)):
    for y,x in enumerate(w):A[y]+=x
  return tuple(A)

def minrow(C):
 if C<2:raise ValueError('nontrivial class alphabet')
 return min((canon(tuple(int(i==j)for i in range(C)))for j in range(C)),key=lambda z:len(z[1]))
def global_term_fee(M):
 # Removing any new term from either chosen code cannot grow
 # count headers, dictionary entries or IDs. Minimum record bytes
 # (2 IDs or nonempty inline fields, mask, minimum active row).
 return 3+len(minrow(M.C)[1])
def exact_birth_fee(M,k):
 if k in M.terms:raise ValueError('new interaction only')
 q,v=minrow(M.C);return len(M.edit(k,q).wire())-len(M.wire())

def interval_add(A,B,scale=1):
 a,b=A;c,d=B
 return tuple(x+scale*(y if scale>=0 else z)for x,y,z in zip(a,c,d)),tuple(x+scale*(z if scale>=0 else y)for x,y,z in zip(b,c,d))
def positive(A):
 return sum(max(0,x)for x in A[1])

class Data:
 """Exact current positive integer masses, labels, binary supports.
 Fixed-point residual bounds pay explicit uncertainty: choose
 Q>5·D·C·N for <1 bit propagation uncertainty in truth decomposition."""
 def __init__(self,masses,Y,postings,spread):
  from numbers import Integral
  mm=tuple(tuple(a)for a in masses);yy=tuple(Y)
  if not mm or not yy or not isinstance(spread,Integral)or isinstance(spread,bool)or any(not isinstance(x,Integral)or isinstance(x,bool)for a in mm for x in a)or any(not isinstance(x,Integral)or isinstance(x,bool)for x in yy):raise ValueError('exact integer masses/labels/spread')
  self.m=tuple(tuple(map(int,a))for a in mm);self.Y=tuple(map(int,yy));self.N=len(self.Y);self.C=C=len(self.m[0]);self.D=spread=int(spread)
  if not self.N or len(self.m)!=self.N or C<2 or any(len(a)!=C or min(a)<=0 for a in self.m)or any(not 0<=y<C for y in self.Y)or spread<1:raise ValueError('positive categorical anchor')
  self.P={f:tuple(sorted(set(I)))for f,I in postings.items()}
  if any(not isinstance(f,bytes)or not f or any(type(i)is not int or not 0<=i<self.N for i in I)for f,I in self.P.items()):raise ValueError('binary posting ABI')
  self.Q=1<<(5*spread*C*self.N).bit_length();self.R=[];self.loss=[];self.weight=[]
  for a,y in zip(self.m,self.Y):
   d=sum(a);r=[(d if j==y else 0)-v for j,v in enumerate(a)];self.R.append((tuple((v*self.Q)//d for v in r),tuple(-((-v*self.Q)//d)for v in r)));self.loss.append(target_interval(a[y],d));self.weight.append((2*spread*(d-a[y])+d-1)//d)
  zero=(0,)*C;self.zero=zero,zero;self.total=self.grad(range(self.N));self.G={f:self.grad(I)for f,I in self.P.items()};self.L={f:sum(self.loss[i]for i in I)for f,I in self.P.items()};self.loss_total=sum(self.loss);self.weight_total=sum(self.weight)
 def grad(self,I):
  a=[0]*self.C;b=[0]*self.C
  for i in I:
   u,v=self.R[i]
   for j in range(self.C):a[j]+=u[j];b[j]+=v[j]
  return tuple(a),tuple(b)
 def cells(self,f,g,I):
  z=self.grad(I);a=self.G[f];b=self.G[g];c00=interval_add(interval_add(interval_add(self.total,a,-1),b,-1),z);c10=interval_add(a,z,-1);c01=interval_add(b,z,-1)
  k=sum(self.loss[i]for i in I);L=(self.loss_total-self.L[f]-self.L[g]+k,self.L[g]-k,self.L[f]-k,k)
  return (c00,c01,c10,z),L
 def exact_gradient(self,I):
  r=[F(0)]*self.C
  for i in I:
   a=self.m[i];d=sum(a)
   for j,v in enumerate(a):r[j]+=int(self.Y[i]==j)-F(v,d)
  return tuple(r)

class Join:
 """Weighted prefix exact candidate join. Pair-specific necessary
 thresholds T_f; negative means no intersection filtering possible.
 Earliest positive common row must lie in both prefixes if weighted
 intersection>max(T_f,T_g). Direct fallback selected by named work."""
 def __init__(self,postings,weights,thresholds):
  self.P=postings;self.W=weights;self.T=thresholds;self.prefix={};self.wild=[];self.idx=defaultdict(list);self.names=[]
  for f,I in sorted(postings.items()):
   t=thresholds[f];A=tuple(i for i in I if weights[i]);z=sum(weights[i]for i in A)
   if t>=0 and z<=t:continue
   self.names.append(f)
   if t<0:self.wild.append(f);continue
   R=[]
   for i in A:
    R.append(i);z-=weights[i]
    if z<=t:break
   self.prefix[f]=tuple(R)
   for i in R:self.idx[i].append(f)
  n=len(self.names);a=len(self.wild);self.direct_work=n*(n-1)//2;self.prefix_work=sum(len(v)**2 for v in self.idx.values())+a*n;self.mode='prefix'if self.prefix_work<self.direct_work else'direct'
 def pairs(self):
  if self.mode=='direct':yield from combinations(self.names,2);return
  W=set(self.wild)
  for f in self.names:
   if f in W:G=(g for g in self.names if g>f)
   else:
    A={g for i in self.prefix[f]for g in self.idx[i]if g>f};A.update(g for g in W if g>f);G=sorted(A)
   for g in G:yield f,g
 def intersect(self,f,g):
  a,b=self.P[f],self.P[g];i=j=0;R=[]
  while i<len(a)and j<len(b):
   if a[i]==b[j]:R.append(a[i]);i+=1;j+=1
   elif a[i]<b[j]:i+=1
   else:j+=1
  return tuple(R)
 def possible(self,f,g,I):
  u=sum(self.W[i]for i in I);return (self.T[f]<0 or u>self.T[f])and(self.T[g]<0 or u>self.T[g])
 def metadata(self):return dict(features=len(self.P),admitted=len(self.names),wild=len(self.wild),direct_pairs=self.direct_work,prefix_work=self.prefix_work,mode=self.mode,prefix_records=sum(map(len,self.prefix.values())))

def join_for(D,M,masks=MASKS):
 fee=8*global_term_fee(M)
 if tuple(masks)==(8,):return Join(D.P,D.loss,{f:fee for f in D.P})
 # |h00|,|a|,|b|<=1; |k|<=2. Positive norm of zero-sum
 # true gradient symmetric under sign. Interval positive upper
 # use both sign directions to retain safe nonstationary bounds.
 def u(G):return max(sum(max(0,x)for x in G[1]),sum(max(0,-x)for x in G[0]))
 u0=u(D.total);V={f:u(g)for f,g in D.G.items()};mx=max(V.values(),default=0)
 T={f:(F(fee)-F(D.D*(u0+v+mx),D.Q)).__floor__()for f,v in V.items()}
 return Join(D.P,D.weight,T)

def dual_bound(D,G,L,mask):
 """Exact safe entropy/cell-cancellation upper. q_i mixture of
 current p_i and observed onehot in active cell c, alpha_c.
 KL convexity gives alpha_c·NLL upper; remaining gradient box
 support. Enumerate binary alpha subsets and one fractional cell
 breakpoint line (safe feasible dual, not global dual optimum)."""
 A=[i for i,h in enumerate(truth(mask))if h];C=D.C;best=None
 H=[G[i][1]for i in A]
 def bound(alpha):
  z=[sum((1-a)*h[y]for a,h in zip(alpha,H))for y in range(C)]
  return sum(a*L[c]for a,c in zip(alpha,A))+F(D.D,D.Q)*sum(max(0,x)for x in z)
 for bits in range(1<<len(A)):
  a=[F(bits>>j&1)for j in range(len(A))];v=bound(a)
  if best is None or v<best:best=v
  for j,h in enumerate(H):
   r=[sum((1-a[k])*G0[y]for k,G0 in enumerate(H)if k!=j)for y in range(C)]
   B={F(0),F(1)}
   for x,z in zip(r,h):
    if z:
     q=1+F(x,z)
     if 0<q<1:B.add(q)
   for q in B:
    b=a.copy();b[j]=q;v=bound(b)
    if v<best:best=v
 return best

def pair_bound(D,M,f,g,I,mask):
 G,L=D.cells(f,g,I);a,b,c,d=coefficients(mask);z=D.zero
 for k,v in ((a,D.total),(b,D.G[f]),(c,D.G[g]),(d,G[3])):
  if k:z=interval_add(z,v,k)
 u=F(D.D*positive(z),D.Q);s=sum(l for l,h in zip(L,truth(mask))if h);v=min(F(s),u)
 fee=exact_birth_fee(M,(f,g,mask))
 if v>8*fee:v=min(v,dual_bound(D,G,L,mask))
 return v-8*fee,dict(tangent=u,support=s,minimum_fee=fee,raw_upper=v)

def active_rows(D,f,g,mask):
 A=set(D.P[f]);B=set(D.P[g]);return tuple(i for i in range(D.N)if activation(mask,i in A,i in B))

class Profile:
 def __init__(self,D,I):self.C=D.C;self.G=Counter((D.m[i],D.Y[i])for i in I)
 def raw(self,w):
  m=min(w);R=Counter()
  for (a,y),n in self.G.items():
   Z=sum(v<<int(x-m)for v,x in zip(a,w));R[sum(a)]+=n;R[Z]-=n;R[2]+=n*(w[y]-m)
  return factor_bag(R)
 def upper(self,L,U):
  # Per-row exact sharp rectangular relaxation: target at upper,
  # every other class at lower. Shared row relaxed only for bound.
  R=Counter()
  for(a,y),n in self.G.items():
   w=list(L);w[y]=U[y];m=min(w);Z=sum(v<<int(x-m)for v,x in zip(a,w));R[sum(a)]+=n;R[Z]-=n;R[2]+=n*(w[y]-m)
  return factor_bag(R)

def addfee(R,fee):
 Q=Counter(R);Q[2]-=8*fee;return factor_bag(Q)

def exact_binary(D,M,key,I,*,deadline=float('inf'),bit_cap=None):
 """Complete paid birth for a binary class row within ±spread
 log-odds difference. Exact unpriced concavity + actual fee plateaus."""
 P=Profile(D,I);m=D.D;old=len(M.wire());cache={}
 def raw(t):
  if t not in cache:cache[t]=P.raw((0,t))
  return cache[t]
 a,b=-m,m;checks=0
 while a<b:
  t=(a+b)//2;c=sign(subbag(raw(t+1),raw(t)),bit_cap,deadline);checks+=1
  if c>0:a=t+1
  else:b=t
 k=a;V=[];l=-m;fee=len(M.edit(key,(0,l)).wire())-old
 for t in range(-m+1,m+1):
  if perf_counter()>=deadline:raise Refuse('binary fee plateaus deadline')
  c=len(M.edit(key,(0,t)).wire())-old
  if c!=fee:V.append((l,t-1,fee));l=t;fee=c
 V.append((l,m,fee));best=0;R=Counter()
 for l,h,c in V:
  t=min(max(k,l),h);Q=addfee(raw(t),c);z=sign(subbag(Q,R),bit_cap,deadline);checks+=1
  if z>0:best=t;R=Q
 return M.edit(key,(0,best)),R,dict(complete=True,raw_optimum=k,fee_plateaus=len(V),exact_signs=checks)

def box_min_row(L,U,D,C):
 """Min payload lower over every possible integer gauge shift
 and all box coordinates independently. Exact lower including
 mandatory sparse nonzero fields; active row excludes zero."""
 best=None
 K={0,D}
 for l,h in zip(L,U):K.update((l,h+1))
 t=64
 while t<=D+1:
  for l,h in zip(L,U):K.update((l-t+1,h+t+1))
  t*=128
 for k in (x for x in K if 0<=x<=D):
  W=[min(max(k,l),h)-k for l,h in zip(L,U)];d=1+sum(ul(zig(x))for x in W);I=[i for i,x in enumerate(W)if x];s=1+ul(len(I))+sum(ul(i)+ul(zig(W[i]))for i in I);v=min(d,s);best=v if best is None else min(v,best)
 return max(len(minrow(C)[1]),best)

def exact_box(D,M,key,I,mask_upper,*,deadline=float('inf'),node_cap=None,bit_cap=None):
 """Complete finite multiticket row search if frontier empty;
 exact positive interval boxes and physical row payload lower.
 Refusal returns mask upper, no forced gain/optimum."""
 C=D.C;P=Profile(D,I);m=D.D;basefee=exact_birth_fee(M,key)-len(minrow(C)[1]);old=len(M.wire());R=Counter();best=M;Q=[];nodes=pruned=0;complete=True
 # Earliest minimum gauge 0; preceding coordinates>=1.
 for j in range(C):
  L=tuple(1 if i<j else 0 for i in range(C));U=tuple(0 if i==j else m for i in range(C));Q.append((L,U))
 # Exact signed residual extreme proposal (not authority until score).
 g=D.exact_gradient(I);w=tuple(m if x>0 else 0 for x in g)
 if min(w)!=max(w):
  X=M.edit(key,w);A=addfee(P.raw(w),len(X.wire())-old)
  if sign(A,bit_cap,deadline)>0:best=X;R=A
 try:
  while Q:
   if perf_counter()>=deadline or(node_cap is not None and nodes>=node_cap):complete=False;break
   L,U=Q.pop();nodes+=1
   if all(x==0 for x in U):continue # OFF tracked separately
   q=addfee(P.upper(L,U),basefee+box_min_row(L,U,m,C))
   if sign(subbag(q,R),bit_cap,deadline)<=0:pruned+=1;continue
   if L==U:
    if min(L)==max(L):continue
    X=M.edit(key,L);v=addfee(P.raw(L),len(X.wire())-old)
    if sign(subbag(v,R),bit_cap,deadline)>0:best=X;R=v
    continue
   j=max(range(C),key=lambda j:U[j]-L[j]);h=(L[j]+U[j])//2
   a=list(U);a[j]=h;b=list(L);b[j]=h+1;Q.append((L,tuple(a)));Q.append((tuple(b),U))
 except Refuse:complete=False
 return best,R,dict(complete=complete,nodes=nodes,pruned=pruned,pending=len(Q),paid_upper=None if complete else mask_upper)

def search(D,M,*,masks=MASKS,deadline=float('inf'),pair_cap=None,node_cap=None,bit_cap=None):
 """Complete declared one-interaction birth if safe join and every
 surviving exact row solve complete. Otherwise explicit valid bound.
 No marginal heredity, no global joint-model optimality."""
 masks=tuple(sorted(set(masks)))
 if not masks or any(h not in MASKS for h in masks)or M.C!=D.C:raise ValueError('declared interaction menu')
 t=perf_counter();J=join_for(D,M,masks);best=M;R=Counter();lo=hi=F(0);pairs=0;masked=0;pruned=0;solved=0;partial=0;complete=True
 global_upper=max(F(0),F(D.loss_total-8*global_term_fee(M)));pending=F(0);H=[]
 for f,g in J.pairs():
  if perf_counter()>=deadline or(pair_cap is not None and pairs>=pair_cap):complete=False;pending=max(pending,global_upper);break
  pairs+=1;I=J.intersect(f,g)
  if not J.possible(f,g,I):continue
  for h in masks:
   k=f,g,h
   if k in M.terms:continue
   masked+=1;u,meta=pair_bound(D,M,f,g,I,h)
   if u<=lo:pruned+=1;continue
   I0=active_rows(D,f,g,h)
   try:
    if D.C==2:X,A,S=exact_binary(D,M,k,I0,deadline=deadline,bit_cap=bit_cap)
    else:X,A,S=exact_box(D,M,k,I0,u,deadline=deadline,node_cap=node_cap,bit_cap=bit_cap)
    solved+=1
    if not S['complete']:partial+=1;complete=False;pending=max(pending,u)
    z=sign(subbag(A,R),bit_cap,deadline)
    if z>0:
     a,b=loginterval(A,bit_cap,deadline);best=X;R=A;lo,hi=a,b
    H.append(dict(complete=S['complete'],kind='binary'if D.C==2 else'box',paid_upper=str(u),**{a:b for a,b in S.items()if a not in('complete','paid_upper')}))
   except Refuse:
    complete=False;partial+=1;pending=max(pending,u)
   if perf_counter()>=deadline:complete=False;pending=max(pending,global_upper);break
  if perf_counter()>=deadline:break
 a,b=lo,hi
 return best,R,dict(complete=complete,pairs=pairs,masked=masked,bound_pruned=pruned,solved=solved,partial=partial,paid_gain=[str(a),str(b)],global_paid_upper=str(max(b,pending)),join=J.metadata(),seconds=perf_counter()-t,row_searches=H,scope='complete finite declared one new Boolean interaction at fixed other logits if complete; actual code and exact conditional likelihood; no joint refit/global family claim')


def maxclosure(weights,requires):
 """Exact rational capacities, source set maximum-weight closure.
 Infinity chosen > sum positive weight, so no dependency cut."""
 keys=tuple(weights);idx={k:i for i,k in enumerate(keys)};n=len(keys);src=n;sink=n+1;A=[[]for _ in range(n+2)]
 W=sum(max(F(0),F(v))for v in weights.values());inf=W+1
 def edge(i,j,c):
  A[i].append([j,F(c),len(A[j])]);A[j].append([i,F(0),len(A[i])-1])
 for k,v in weights.items():
  i=idx[k];v=F(v)
  if v>0:edge(src,i,v)
  elif v<0:edge(i,sink,-v)
 for k,L in requires.items():
  for j in L:edge(idx[k],idx[j],inf)
 flow=F(0);rounds=aug=0
 # Exact Edmonds-Karp; finite augmentations independent of
 # capacity magnitudes, generic small source control. No speed claim.
 from collections import deque
 while True:
  pred={src:None};q=deque([src])
  while q and sink not in pred:
   i=q.popleft()
   for k,(j,c,r)in enumerate(A[i]):
    if c>0 and j not in pred:pred[j]=(i,k);q.append(j)
  rounds+=1
  if sink not in pred:break
  i=sink;v=None
  while i!=src:
   j,k=pred[i];c=A[j][k][1];v=c if v is None else min(v,c);i=j
  i=sink
  while i!=src:
   j,k=pred[i];e=A[j][k];e[1]-=v;A[i][e[2]][1]+=v;i=j
  flow+=v;aug+=1
 S={keys[i]for i in pred if i<n};value=sum(F(weights[k])for k in S)
 if value!=W-flow or any(not set(requires.get(k,())).issubset(S)for k in S):raise AssertionError('exact maxclosure')
 return value,S,dict(nodes=n,rounds=rounds,augmentations=aug)

def joint_birth_upper(M,tangent):
 """Any simultaneous new terms with other logits fixed:
 raw gain≤sum exact anchor tangent row support bounds. Code
 lower separately inline/dictionary, never sum one-term full fees.
 Actual dictionary reuse max closure. Nonnegative upper includes OFF.
 Caller must supply ALL allowed terms or safe per-term exclusion;
 no claim about omitted unknown library entries."""
 R={k:F(v)for k,v in tangent.items()if k not in M.terms};C=M.C;row=len(minrow(C)[1]);old=len(M.wire());keys={x for f,g,h in M.terms for x in(f,g)};extra=tuple(sorted(keys-set(M.basekeys)));baseI={f:i for i,f in enumerate(M.basekeys)}
 def offset(mode):
  if M.terms:return len(M.mode_wire(mode))-old
  # New nonempty header actual minimum, including active count
  # and dictionary count, not counted for OFF.
  return 4+len(field(M.base))+ul(C)+1+1+int(mode==1)-old
 def idmin(f):
  if f in baseI:return ul(baseI[f])
  from bisect import bisect_left
  return ul(len(M.basekeys)+bisect_left(extra,f))
 v0={k:v-8*(row+1+len(field(k[0]))+len(field(k[1])))for k,v in R.items()};S0={k for k,v in v0.items()if v>0};u0=max(F(0),sum(v0[k]for k in S0)-8*offset(0))
 W={};req={}
 for k,v in R.items():
  f,g,h=k;z=v-8*(row+1+idmin(f)+idmin(g))
  # Nonpositive term cannot enable another term's key dependency
  # or improve a positive-cost closure; safe discard for upper.
  if z<=0:continue
  a=('term',k);W[a]=z;req[a]=[]
  for x in(f,g):
   if x not in M.basekeys and x not in keys:
    q=('key',x);W[q]=F(-8*len(field(x)));req[a].append(q)
 u,S,meta=maxclosure(W,req);u1=max(F(0),u-8*offset(1));S1={k[1]for k in S if k[0]=='term'}
 return max(u0,u1),dict(inline_upper=u0,dictionary_upper=u1,inline_offset=offset(0),dictionary_offset=offset(1),inline_offer=S0,dictionary_offer=S1,closure=meta,scope='simultaneous birth tangent+actual monotone lower; all allowed terms or safely excluded only')

def joint_screen(D,M,*,masks=MASKS,deadline=float('inf'),pair_cap=None):
 """Complete tangent term library for joint maxclosure bound.
 Unlike exact one-term search, do not prune by each standalone
 feature fee or cell entropy dual, since sharing and interactions
 invalidate summing those individually optimized bounds."""
 masks=tuple(sorted(set(masks)))
 if not masks or any(h not in MASKS for h in masks)or M.C!=D.C:raise ValueError('declared joint truth masks')
 # For AND joint terms use tangent JOIN, not NLL support: summing
 # individual support raw bounds is not safe under overlapping terms.
 J=join_for(D,M,tuple(MASKS));T={};n=0;complete=True
 for f,g in J.pairs():
  if perf_counter()>=deadline or(pair_cap is not None and n>=pair_cap):complete=False;break
  n+=1;I=J.intersect(f,g)
  if not J.possible(f,g,I):continue
  z=D.grad(I)
  for h in masks:
   k=f,g,h
   if k in M.terms:continue
   a,b,c,d=coefficients(h);R=D.zero
   for m,v in((a,D.total),(b,D.G[f]),(c,D.G[g]),(d,z)):
    if m:R=interval_add(R,v,m)
   v=F(D.D*positive(R),D.Q)
   if v>8*global_term_fee(M):T[k]=v
 u,meta=joint_birth_upper(M,T)
 # If join incomplete, missing potentially positive terms not
 # bounded by this partial closure. Return universal raw loss
 # ceiling separately, never fake joint exclusion.
 return u if complete else F(D.loss_total),T,dict(complete=complete,join=J.metadata(),pairs=n,terms=len(T),partial_closure_upper=u,closure=meta,scope='all joint terms screened by minimum per-term tangent fee only; incomplete universal raw upper')

