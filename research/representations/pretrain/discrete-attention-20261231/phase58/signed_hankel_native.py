"""Learn an exact signed observable model from raw prefix-probability queries,
then compile constant-mass affine/reset operators with a proved shared metric.
Rank cap is a declared population contract; finite data alone do not certify it.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import prod
from rational_positional_shift import dot,mv,inverse,metric
from adaptive_signed_precision import ceil_log2,delta_len,round_dyadic
import time

def mm(A,B):return tuple(tuple(dot(a,b)for b in zip(*B))for a in A)
def tr(A):return tuple(zip(*A))
def rm(x,A):return tuple(dot(x,y)for y in zip(*A))
def words(A,k):return product(A,repeat=k)
def realize(oracle,A,rank_cap,seconds=None):
 if rank_cap<1:raise ValueError('rank cap')
 f=lru_cache(None)(lambda w:F(oracle(w)))
 if f(())!=1:raise ValueError('prefix normalization')
 P=[()];S=[()];H=((F(1),),);I=H;t=time.perf_counter();end=float('inf')if seconds is None else t+seconds
 while len(P)<rank_cap:
  hit=None
  # Exact complete menu of lengths<rank_cap; explore shorter total length
  # before longer; stop as soon as rank cap certified attained.
  for k in range(2*(rank_cap-1)+1):
   for a in range(max(0,k-rank_cap+1),min(k,rank_cap-1)+1):
    b=k-a
    for p in words(A,a):
     if p in P:continue
     x=rm(tuple(f(p+s)for s in S),I)
     for s in words(A,b):
      if time.perf_counter()>=end:return None,dict(status='unresolved',rank=len(P),queries=f.cache_info().misses)
      if s in S:continue
      if f(p+s)!=dot(x,tuple(f(q+s)for q in P)):hit=p,s;break
     if hit:break
    if hit:break
   if hit:break
  if not hit:break
  p,s=hit;P.append(p);S.append(s)
  H=tuple(tuple(f(p+s)for s in S)for p in P);I=inverse(H)
 M=tuple(mm(I,tuple(tuple(f(p+(a,)+s)for s in S)for p in P))for a in A)
 alpha=tuple(f(s)for s in S);omega=mv(I,tuple(f(p)for p in P))
 return (tuple(A),alpha,M,omega),dict(status='rank-contract exact',rank=len(P),queries=f.cache_info().misses,P=P,S=S,seconds=time.perf_counter()-t)

def rref(A,n):
 A=[list(map(F,a))for a in A];piv=[];k=0
 for j in range(n):
  i=next((i for i in range(k,len(A))if A[i][j]),None)
  if i is None:continue
  A[i],A[k]=A[k],A[i];q=A[k][j];A[k]=[x/q for x in A[k]]
  for i in range(len(A)):
   if i!=k and A[i][j]:
    q=A[i][j];A[i]=[x-q*y for x,y in zip(A[i],A[k])]
  piv.append(j);k+=1
 return A,piv
def nullspace(A,n):
 R,J=rref(A,n);V=[]
 for k in range(n):
  if k in J:continue
  x=[F(0)]*n;x[k]=1
  for i,j in enumerate(J):x[j]=-R[i][k]
  V.append(tuple(x))
 return V
def solve(A,b,n):
 R,J=rref([tuple(a)+(v,)for a,v in zip(A,b)],n)
 if any(not any(a[:n])and a[n] for a in R):return None
 x=[F(0)]*n
 for i,j in enumerate(J):x[j]=R[i][n]
 return tuple(x)
def spd(G):
 A=[list(map(F,row))for row in G];n=len(A)
 if any(A[i][j]!=A[j][i]for i in range(n)for j in range(n)):return False
 for k in range(n):
  if A[k][k]<=0:return False
  for i in range(k+1,n):
   for j in range(k+1,n):A[i][j]-=A[i][k]*A[k][j]/A[k][k]
 return True
def psd(G):
 A=[list(map(F,row))for row in G];n=len(A)
 if any(A[i][j]!=A[j][i]for i in range(n)for j in range(n)):return False
 for k in range(n):
  if A[k][k]<0:return False
  if not A[k][k]:
   if any(A[k][j]for j in range(k+1,n)):return False
   continue
  for i in range(k+1,n):
   for j in range(k+1,n):A[i][j]-=A[i][k]*A[k][j]/A[k][k]
 return True
def det(A):
 A=[list(map(F,row))for row in A];n=len(A);z=F(1)
 for j in range(n):
  i=next((i for i in range(j,n)if A[i][j]),None)
  if i is None:return F(0)
  if i!=j:A[i],A[j]=A[j],A[i];z=-z
  q=A[j][j];z*=q
  for i in range(j+1,n):
   if A[i][j]:
    v=A[i][j]/q;A[i]=[a-v*b for a,b in zip(A[i],A[j])]
 return z
def contractive(G,A):
 X=mm(mm(tr(A),G),A);return psd(tuple(tuple(a-b for a,b in zip(x,y))for x,y in zip(G,X)))
def shared_metric(As,d):
 idx=tuple((i,j)for i in range(d)for j in range(i,d));n=len(idx)
 def unpack(v):
  D=dict(zip(idx,v));return tuple(tuple(D[min(i,j),max(i,j)]for j in range(d))for i in range(d))
 I=tuple(tuple(F(i==j)for j in range(d))for i in range(d))
 def valid(G):return spd(G) and all(contractive(G,A)for A in As)
 if valid(I):return I
 B=[unpack(tuple(F(i==j)for i in range(n)))for j in range(n)]
 E=[]
 for A in As:
  # Nonexpansive and |det|=1 implies all metric singular values one.
  if abs(det(A))!=1:continue
  V=[mm(mm(tr(A),G),A)for G in B]
  for i,j in idx:E.append(tuple(X[i][j]-G[i][j]for X,G in zip(V,B)))
 for v in nullspace(E,n):
  for s in (1,-1):
   G=unpack(tuple(s*x for x in v))
   if valid(G):return G
 return None # unresolved, not impossibility of positive metric
def compile_native(model):
 A,alpha,M,omega=model;r=len(alpha);d=r-1;j=next(i for i,w in enumerate(omega)if w);J=tuple(i for i in range(r)if i!=j)
 b=tuple(F(i==j)/omega[j]for i in range(r));V=tuple(tuple(F(i==k)-F(i==j)*omega[k]/omega[j]for i in range(r))for k in J)
 P=[mv(X,omega)for X in M];P.append(tuple(w-sum(q[i]for q in P)for i,w in enumerate(omega)))
 readout=tuple((dot(b,p),tuple(dot(v,p)for v in V))for p in P)
 ops=[];As=[];bs=[];intrinsic=None
 for a,(X,p) in enumerate(zip(M,P)):
  i=next((i for i,q in enumerate(p)if q),None)
  if i is not None:
   reset=tuple(q/p[i]for q in X[i])
   if all(row==tuple(q*v for v in reset)for q,row in zip(p,X)):
    ops.append(('reset',tuple(reset[k]for k in J)));continue
  c=p[j]/omega[j]
  if c and p==tuple(c*w for w in omega):
   AA=tuple(tuple(dot(v,tuple(X[i][k]for i in range(r)))/c for v in V)for k in J)
   bb=tuple(dot(b,tuple(X[i][k]for i in range(r)))/c for k in J)
   ops.append(('affine',AA,bb));As.append(AA);bs.append(bb)
  else:
   if intrinsic is None:
    from reachable_affine_compiler import affine_maps
    intrinsic,_=affine_maps(model)
   if intrinsic is None or intrinsic[a] is None:return None,dict(status='general projective fallback',reason='symbol')
   Y=intrinsic[a];AA=tuple(tuple(dot(v,tuple(Y[i][k]for i in range(r)))for v in V)for k in J)
   bb=tuple(dot(b,tuple(Y[i][k]for i in range(r)))for k in J)
   if not any(v for row in AA for v in row):ops.append(('reset',bb))
   else:ops.append(('affine',AA,bb));As.append(AA);bs.append(bb)
 G=shared_metric(As,d)
 if G is None:return None,dict(status='general projective fallback',reason='metric unresolved')
 C=solve([tuple(F(i==k)-AA[i][k]for k in range(d))for AA in As for i in range(d)],[q for bb in bs for q in bb],d)
 if C is None:return None,dict(status='general projective fallback',reason='common center')
 init=tuple(alpha[k]for k in J)
 D=[init]+[x[1]for x in ops if x[0]=='reset']
 R2=max(metric(G,tuple(x-y for x,y in zip(z,C)),tuple(x-y for x,y in zip(z,C)))for z in D)
 GI=inverse(G);readnorm=tuple(metric(GI,c,c)for v,c in readout)
 return dict(alphabet=A,init=init,ops=tuple(ops),readout=readout,G=G,center=C,radius2=R2,readnorm=readnorm),dict(status='nonexpansive/reset',dimension=d,affine=len(As),resets=len(ops)-len(As))
def ellipsoid_positive(B):
 return all((v:=w+dot(c,B['center']))>0 and v*v>B['radius2']*a for (w,c),a in zip(B['readout'],B['readnorm']))

def proper_eps(B,eps):
 eps=F(eps)
 if eps<=0:raise ValueError('TV allowance')
 # Choose rational G-error allowance using TV Lipschitz and exact ellipsoid
 # positivity with triangle squared bound (R+E)^2≤2(R²+E²), tighten by a
 # variable exact rational upper radius. Return None if base ellipsoid cannot
 # prove strictly positive. No false exclusion of a proper general model.
 d=len(B['init']);G=B['G'];R2=B['radius2'];R=F(0)if not R2 else F(2)**((ceil_log2(R2)+1)//2)
 # refine radius only when needed; actual target E from dyadic reductions.
 if not ellipsoid_positive(B):return None
 E=F(2)**(-max(0,ceil_log2(F(1,eps))))
 W=len(B['readout'])*sum(B['readnorm'])/4
 # Exact rational upper sqrt radius by bisection alongside precision.
 lo=F(0);hi=R
 while True:
  if W*E*E<=eps*eps and all((w+dot(c,B['center']))**2>(hi+E)**2*a for (w,c),a in zip(B['readout'],B['readnorm'])):return E
  E/=2
  r=(lo+hi)/2
  if r*r<R2:lo=r
  else:hi=r

def raw_prob(B,z):return tuple(w+dot(c,z)for w,c in B['readout'])
def advance(B,z,a):
 op=B['ops'][a]
 if op[0]=='reset':return op[1]
 return tuple(u+v for u,v in zip(mv(op[1],z),op[2]))
def round_state(B,z,t,E):
 d=len(z)
 if not d:return z,0
 q=F(d)*sum(B['G'][i][i]for i in range(d))/(4*E*E)
 p=max(0,(ceil_log2(q)+1)//2+delta_len(t))
 return tuple(round_dyadic(x,p)for x in z),p

def uv(n):
 if n<0:raise ValueError('negative varint')
 b=bytearray()
 while n>=128:b.append((n&127)|128);n>>=7
 b.append(n);return bytes(b)
def num(q):
 q=F(q);a=q.numerator;return uv(2*a if a>=0 else -2*a-1)+uv(q.denominator-1)
def vec(q):return b''.join(map(num,q))
def wire(B):
 d=len(B['init']);A=B['alphabet'];T=tuple(dict.fromkeys(B['ops']));I={a:i for i,a in enumerate(T)}
 P=B['readout'];expected=(1-sum(w for w,c in P[:-1]),tuple(-sum(c[i]for w,c in P[:-1])for i in range(d)))
 if len(P)!=len(A)+1 or P[-1]!=expected:raise ValueError('STOP complement')
 if any(not isinstance(a,int)or a<0 for a in A):raise ValueError('integer token IDs')
 z=b'SHN1'+uv(d)+uv(len(A))+b''.join(map(uv,A))+vec(B['init'])+uv(len(T))
 for op in T:
  z+=b'\0'+vec(op[1])if op[0]=='reset'else b'\1'+b''.join(map(vec,op[1]))+vec(op[2])
 z+=b''.join(uv(I[a])for a in B['ops'])
 z+=b''.join(num(w)+vec(c)for w,c in B['readout'][:-1])
 G=B['G'];identity=all(G[i][j]==int(i==j)for i in range(d)for j in range(d))
 z+=b'\0'if identity else b'\1'+vec(G[i][j]for i in range(d)for j in range(i,d))
 return z

def read(z):
 if not z.startswith(b'SHN1'):raise ValueError('magic')
 i=4
 def u():
  nonlocal i
  a=0;s=0
  while True:
   if i>=len(z):raise ValueError('truncated')
   q=z[i];i+=1;a|=(q&127)<<s
   if q<128:return a
   s+=7
 def n():
  a=u();b=u()+1;return F(a//2 if a%2==0 else -(a//2)-1,b)
 d=u();m=u();A=tuple(u()for _ in range(m));I=tuple(n()for _ in range(d));T=[]
 for _ in range(u()):
  q=u()
  if q==0:T.append(('reset',tuple(n()for _ in range(d))))
  elif q==1:T.append(('affine',tuple(tuple(n()for _ in range(d))for _ in range(d)),tuple(n()for _ in range(d))))
  else:raise ValueError('operator')
 ops=tuple(T[u()]for _ in range(m));P=[(n(),tuple(n()for _ in range(d)))for _ in range(m)]
 P.append((1-sum(w for w,c in P),tuple(-sum(c[j]for w,c in P)for j in range(d))))
 t=u()
 if t==0:G=tuple(tuple(F(j==k)for k in range(d))for j in range(d))
 elif t==1:
  H={(a,b):n()for a in range(d)for b in range(a,d)}
  G=tuple(tuple(H[min(a,b),max(a,b)]for b in range(d))for a in range(d))
 else:raise ValueError('metric')
 As=[op[1]for op in ops if op[0]=='affine'];bs=[op[2]for op in ops if op[0]=='affine']
 if i!=len(z)or len(set(A))!=m or not spd(G)or any(not contractive(G,a) for a in As):raise ValueError('invalid')
 C=solve([tuple(F(a==b)-AA[a][b]for b in range(d))for AA in As for a in range(d)],[q for bb in bs for q in bb],d)
 if C is None:raise ValueError('center')
 D=[I]+[op[1]for op in ops if op[0]=='reset'];R2=max(metric(G,tuple(x-y for x,y in zip(v,C)),tuple(x-y for x,y in zip(v,C)))for v in D)
 Ginv=inverse(G);B=dict(alphabet=A,init=I,ops=ops,readout=tuple(P),G=G,center=C,radius2=R2,readnorm=tuple(metric(Ginv,c,c)for w,c in P))
 if not ellipsoid_positive(B):raise ValueError('no strict properness certificate')
 if wire(B)!=z:raise ValueError('noncanonical')
 return B

def precision_budget(B,row_tv=None,raw_kl_bits=None,raw_tv=None):
 """Select a rigorously sufficient state error from user quality contract.
 True STOP floor and approximate category floors from invariant ellipsoids;
 full raw KL chain rule (natural log<=chi², ln2>1/2) and coupling.
 This is sufficient, not optimum precision or empirical accuracy.
 """
 V=[w+dot(c,B['center'])for w,c in B['readout']];A=B['readnorm'];R2=B['radius2']
 if not ellipsoid_positive(B):return None
 T=[row_tv,raw_kl_bits,raw_tv]
 if not any(x is not None for x in T)or any(x is not None and F(x)<=0 for x in T):raise ValueError('quality contract')
 W=F(len(V),4)*sum(A)
 s=(V[-1]**2-R2*A[-1])/(2*V[-1])
 hi=F(0)if not R2 else F(2)**((ceil_log2(R2)+1)//2);lo=F(0);E=F(1)
 while True:
  R=(hi+E)**2
  m=min((v*v-R*a)/(2*v)for v,a in zip(V,A))
  if m>0:
   delta2=W*E*E
   kl=4*delta2/(m*s)
   if (row_tv is None or delta2<=F(row_tv)**2)and (raw_kl_bits is None or kl<=F(raw_kl_bits))and (raw_tv is None or delta2<=(F(raw_tv)*s)**2):
    return dict(E=E,STOPfloor=s,rowfloor=m,rowTV2=delta2,rawKLbitsUpper=kl,rawTV2Upper=min(F(1),delta2/(s*s)))
  E/=2;r=(lo+hi)/2
  if r*r<R2:lo=r
  else:hi=r
