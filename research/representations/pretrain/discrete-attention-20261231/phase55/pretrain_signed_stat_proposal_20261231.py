"""Lawful signed affine/reset proposal from measured prefix geometry.
Rational metric/reflection retraction fixes every exact isometry, not
projection of individual signed entries that could break properness."""
from signed_stat_core import *
# Actual root SHN1 reader/writer, exact rational algebra ABI.
from signed_hankel_native import mm,tr,rm,rref,solve,spd,wire,read,raw_prob,advance
from rational_positional_shift import dot,mv,inverse,metric
from math import lcm
def eye(d):return tuple(tuple(F(i==j)for j in range(d))for i in range(d))
def plus(a,b):return tuple(x+y for x,y in zip(a,b))
def minus(a,b):return tuple(x-y for x,y in zip(a,b))
def scale(a,c):return tuple(c*x for x in a)
def norm(G,v):return metric(G,v,v)
def orthogonal_basis(G):
 d=len(G);Q=[]
 for i in range(d):
  x=eye(d)[i]
  for u in Q:x=minus(x,scale(u,metric(G,u,x)/norm(G,u)))
  if not norm(G,x)>0:raise ValueError("SPD")
  Q.append(x)
 return tuple(Q)
def reflection(G,v):
 d=len(v);n=norm(G,v)
 if not n:return eye(d)
 w=mv(G,v)
 return tuple(tuple(F(i==j)-2*v[i]*w[j]/n for j in range(d))for i in range(d))
def isometric_retract(A,G):
 """Rational G-orthogonal retraction. On an exact isometry returns A
 identically. For noisy A choose reflection/no reflection minimizing
 current desired basis residual, exact isometry always. No globally
 nearest metric projection assertion."""
 d=len(G)
 if not spd(G):raise ValueError("metric")
 U=orthogonal_basis(G);T=eye(d);Q=[];log=Counter()
 for u in U:
  x=mv(T,u);y=mv(A,u)
  for q in Q:y=minus(y,scale(q,metric(G,q,y)/norm(G,q)))
  v=minus(x,y)
  if norm(G,v):
   R=reflection(G,v);z=mv(R,x)
   if norm(G,minus(z,y))<norm(G,minus(x,y)):
    T=mm(R,T);log["reflections"]+=1
  Q.append(mv(T,u))
 assert mm(mm(tr(T),G),T)==G
 return T,dict(log)
def simplest_positive(lo,hi):
 # Existing exact Euclidean reciprocal routine from experiments
 # anchor_terminal_inverse.py. No new denominator bound.
 lo,hi=F(lo),F(hi);S=[]
 if not 0<=lo<=hi:raise ValueError("interval")
 while True:
  a=-((-lo.numerator)//lo.denominator);b=hi.numerator//hi.denominator
  if a<=b:x=F(a);break
  n=lo.numerator//lo.denominator;S.append(n);lo,hi=1/(hi-n),1/(lo-n)
 while S:x=S.pop()+1/x
 return x
def simplest(lo,hi):
 if lo>hi:raise ValueError("interval")
 if lo<=0<=hi:return Z
 if hi<0:return -simplest_positive(-hi,-lo)
 return simplest_positive(lo,hi)
def least(X,Y,W):
 """Exact weighted least squares, canonical free variables zero.
 Proposal geometry, not statistical independence of measured points."""
 X=tuple(X);Y=tuple(Y);W=tuple(map(F,W))
 if not X or len(X)!=len(Y)or len(X)!=len(W)or min(W)<=0:raise ValueError("observed regression")
 d=len(X[0]);m=len(Y[0]);A=tuple(tuple(sum((w*x[i]*x[j]for x,w in zip(X,W)),Z)for j in range(d))for i in range(d))
 b=tuple(tuple(sum((w*x[i]*y[j]for x,y,w in zip(X,Y,W)),Z)for i in range(d))for j in range(m))
 V=tuple(solve(A,q,d)for q in b)
 if any(x is None for x in V):raise AssertionError("normal equations")
 return V
def metric_fit(As,d):
 """Rational trace-constrained least-squares invariant metric
 proposal. No optimal SPD search or completeness assertion."""
 if not As or not d:return eye(d)
 J=tuple((i,j)for i in range(d)for j in range(i,d));n=len(J)
 V=[]
 for i,j in J:V.append(tuple(tuple(F((a,b)==(i,j)or(a,b)==(j,i))for b in range(d))for a in range(d)))
 X=[]
 for A in As:
  E=tuple(mm(mm(tr(A),R),A)for R in V)
  for i,j in J:X.append(tuple(Y[i][j]-R[i][j]for Y,R in zip(E,V)))
 K=tuple(tuple(sum((x[i]*x[j]for x in X),Z)for j in range(n))for i in range(n))
 t=tuple(F(i==j)for i,j in J);S=tuple(a+(c,)for a,c in zip(K,t))+(t+(Z,),)
 p=solve(S,(Z,)*n+(F(d),),n+1)
 if p is None:return None
 D=dict(zip(J,p));G=tuple(tuple(D[min(i,j),max(i,j)]for j in range(d))for i in range(d))
 return G if spd(G) else None
def normalize_metric(G):
 if not G:return G
 if all(G[i][j]==(G[0][0]if i==j else 0)for i in range(len(G))for j in range(len(G))):return eye(len(G))
 d=lcm(*(x.denominator for r in G for x in r));V=tuple(tuple(int(x*d)for x in r)for r in G);g=gcd(*(abs(x)for r in V for x in r))
 return tuple(tuple(F(x,g)for x in r)for r in V)
def certified(B):
 # Actual SHN1 read reconstructs center/radius and metric, exact
 # all-reachable invariant ellipsoid sufficient certificate. Not
 # necessary for arbitrary proper signed models.
 for (w,c),u in zip(B["readout"],B["readnorm"]):
  a=w+dot(c,B["center"])
  if a<0 or a*a<B["radius2"]*u:return False
 return True
def proper_candidate(A,init,updates,raw_rows,G,center,*,fallback=None,const=()):
 d=len(init);G=normalize_metric(G)
 As=[];ops=[];log=Counter()
 for op in updates:
  if op[0]=="reset":ops.append(op);continue
  T,L=isometric_retract(op[1],G);log.update(L)
  ops.append(("affine",T,minus(center,mv(T,center))));As.append(T)
 # Actual SHN1 loader chooses a canonical solution when center is
 # nonunique. Use that same center for certificate rather than merely
 # a valid different fixed point with possibly looser invariant ball.
 E=[(tuple(F(i==j)-op[1][i][j]for j in range(d)),op[2][i])for op in ops if op[0]=="affine"for i in range(d)]
 center=solve(tuple(a for a,b in E),tuple(b for a,b in E),d)
 if center is None:raise AssertionError("constructed common center")
 R2=max(norm(G,minus(z,center))for z in (init,)+tuple(op[1]for op in ops if op[0]=="reset"));GI=inverse(G)
 # readout columns (intercept, signed coeff), include implicit STOP;
 # exact normalized rows. Declare constant subset by zeroing coefficients.
 rows=list(raw_rows);c=[tuple(x) if j not in const else (Z,)*d for j,(w,x) in enumerate(rows[:-1])]
 c.append(tuple(-sum((x[i]for x in c),Z)for i in range(d)))
 p=tuple(w+dot(x,center)for (w,_),x in zip(rows[:-1],c[:-1]));p=p+(1-sum(p,Z),)
 mode="observed_center"
 if any(x<=0 for x in p):
  p=tuple(map(F,fallback))if fallback is not None else (F(1,len(rows)),)*len(rows)
  if any(x<=0 for x in p)or sum(p,Z)!=1:raise ValueError("positive proper fallback")
  mode="fallback_center"
 t=O;Q=tuple(norm(GI,x)for x in c)
 while any(a*a<=t*t*R2*u for a,u in zip(p,Q)):t/=2;log["shrink_steps"]+=1
 c=tuple(scale(x,t)for x in c);readout=tuple((a-dot(x,center),x)for a,x in zip(p,c))
 B={"alphabet":tuple(A),"init":init,"ops":tuple(ops),"readout":readout,"G":G}
 z=wire(B);R=read(z)
 if not certified(R):raise AssertionError("proper")
 return R,z,dict(log,center_mode=mode,shrink=str(t))
def gauge(B,S,origin):
 """Exact affine coordinate change z'=S(z-origin); metric scalar
 normalization optional. All raw law invariant incl STOP."""
 d=len(origin);I=inverse(S);G=normalize_metric(mm(mm(tr(I),B["G"]),I));ops=[]
 def state(x):return mv(S,minus(x,origin))
 for op in B["ops"]:
  if op[0]=="reset":ops.append(("reset",state(op[1])))
  else:
   T=mm(mm(S,op[1]),I);b=mv(S,minus(plus(mv(op[1],origin),op[2]),origin));ops.append(("affine",T,b))
 rows=tuple((w+dot(c,origin),rm(c,I))for w,c in B["readout"])
 z=wire(dict(alphabet=B["alphabet"],init=state(B["init"]),ops=tuple(ops),readout=rows,G=G));R=read(z)
 if not certified(R):raise AssertionError("gauge certificate")
 return R,z
def geometry(S,probes,op,kinds,*,delta=None,bisections=0,simple=False):
 """Conditional prefix statistics as observable signed coordinate
 proposal. No declared denominator or exact true rank assumption.
 Probes/head topology supplied by candidate selector."""
 A=S.A;d=len(probes);z={}
 for h in S.hist:
  if any(len(h)+len(v)>S.H for v in probes):continue
  y=[]
  for v in probes:
   if simple:
    if delta is None:raise ValueError("confidence")
    y.append(simplest(*S.conditional_prefix(h,v,delta,bisections)))
   else:y.append(F(S.count(h+v),S.count(h)))
  z[h]=tuple(y)
 if ()not in z:raise Refuse("insufficient probe coverage")
 H=tuple(z);X=tuple((O,)+z[h]for h in H);W=tuple(S.count(h)for h in H)
 read=least(X,tuple(tuple(F(c,S.count(h))for c in S.C[h])for h in H),W)
 rows=tuple((r[0],r[1:])for r in read)
 Q=[]
 for j,kind in enumerate(kinds):
  E=tuple((h,a)for h in H for a in A if op[a]==j and h+(a,)in z and S.C[h][S.ids[a]])
  if not E:raise Refuse("unobserved operation proposal")
  w=tuple(S.C[h][S.ids[a]]for h,a in E);Y=tuple(z[h+(a,)]for h,a in E)
  if kind=="reset":Q.append(("reset",tuple(sum((c*y[i]for c,y in zip(w,Y)),Z)/sum(w)for i in range(d))))
  else:
   R=least(tuple((O,)+z[h]for h,a in E),Y,w);Q.append(("affine",tuple(r[1:]for r in R),tuple(r[0]for r in R)))
 As=tuple(x[1]for x in Q if x[0]=="affine");bs=tuple(x[2]for x in Q if x[0]=="affine");R=[]
 for U,b in zip(As,bs):
  for i in range(d):R.append((tuple(F(i==k)-U[i][k]for k in range(d)),(b[i],)))
 center=least(tuple(x for x,y in R),tuple(y for x,y in R),(O,)*len(R))[0] if R else (Z,)*d
 p=tuple(F(sum(C[i]for C in S.C.values())*2+1,2*S.visits+S.m)for i in range(S.m))
 G0=metric_fit(As,d);metrics=tuple(dict.fromkeys((eye(d),)+( (G0,)if G0 is not None else ())))
 return dict(init=z[()],updates=tuple(Q[op[a]]for a in A),readout=rows,center=center,metrics=metrics,fallback=p,observed_states=len(z))
def proposals(S,probes,op,kinds,*,const=(),delta=None,bisections=0):
 """Empirical and confidence-simple matched geometry, then exact
 lawful candidates in multiple measured metric/gauge choices.
 Actual full code and likelihood authority must select, not LS score."""
 D={}
 for simple in (False,True)if delta is not None else(False,):
  try:
   Y=geometry(S,probes,op,kinds,delta=delta,bisections=bisections,simple=simple)
   for G in Y["metrics"]:
    B,w,L=proper_candidate(S.A,Y["init"],Y["updates"],Y["readout"],G,Y["center"],fallback=Y["fallback"],const=const)
    R,z=gauge(B,eye(len(Y["init"])),B["center"])
    for x,v in ((B,w),(R,z)):
     D.setdefault(v,(x,L,simple,Y["observed_states"]))
  except Refuse:continue
 return tuple(D.items())

def probe_menu(S,d):
 """Finite measured observable coordinate proposals across every
 admissible probe depth, no hand-selected suffixes or rank claim.
 Exact weighted residual column pivoting; missing events empirical0
 only. Complete code search never restricts true gauge to this menu."""
 if d<1:return ((),)
 words=set()
 for h,C in S.C.items():
  for a,i in S.ids.items():
   if C[i]:
    u=h+(a,)
    for k in range(len(u)):words.add(u[k:])
 out=[]
 for L in range(1,S.H):
  H=tuple(h for h in S.hist if len(h)+L<=S.H);W=tuple(S.count(h)for h in H)
  V=tuple(sorted(w for w in words if len(w)<=L));D=[]
  if not H or len(V)<d:continue
  for v in V:
   x=tuple(F(S.count(h+v),S.count(h)) for h in H);a=sum((c*q for c,q in zip(W,x)),Z)/sum(W)
   D.append(tuple(q-a for q in x))
  sel=[]
  for _ in range(d):
   def inn(x,y):return sum((w*a*b for w,a,b in zip(W,x,y)),Z)
   j=max(range(len(D)),key=lambda i:(inn(D[i],D[i]),-i));u=D[j];p=inn(u,u)
   if not p:break
   sel.append(V[j]);D=[minus(x,scale(u,inn(x,u)/p))for x in D]
  if len(sel)==d and tuple(sel)not in out:out.append(tuple(sel))
 return tuple(out)
