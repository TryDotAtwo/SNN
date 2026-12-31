"""Bounded-interval weighted COPY as exact finite-control rational
observer. Cheap universal donor-projective cert, count-rank compression,
affine launch proof, and complete raw equality fallback.
"""
from rational_observer import *
from itertools import product
from functools import cached_property,lru_cache
from math import lcm,ceil,log2

def ui(x):return type(x)is int and x>=0

class Key:
 def __init__(self,alphabet,delta,W,q0=0):
  A=tuple(alphabet);D=tuple(tuple(r)for r in delta);n=len(D);V=tuple(tuple(map(rat,r))for r in W)
  if not A or len(A)!=len(set(A))or any(not ui(a)or a>255 for a in A)or not ui(q0)or q0>=n or any(len(r)!=len(A)or any(not ui(q)or q>=n for q in r)for r in D)or len(V)!=n or any(len(r)!=n or any(w<=0 for w in r)for r in V):raise ValueError("finite positive key")
  self.A=A;self.ai={a:i for i,a in enumerate(A)};self.D=D;self.W=V;self.q0=q0;self.Q=n
  R=[q0];J={q0}
  for q in R:
   for r in D[q]:
    if r not in J:J.add(r);R.append(r)
  self.reachable=tuple(sorted(R))
 def step(self,q,a):return self.D[q][self.ai[a]]
 @classmethod
 def library(cls,L,A,W):return cls(A,tuple(tuple(L.delta(a)[q]for a in A)for q in range(L.n)),W)

def projective(A,C,budget=None):
 """Exact iff weights of each eligible donor START on each history
 are proportional by a common positive multiplier. Both include all
 previous starts (root always eligible). Stronger than raw law."""
 B=Budget()if budget is None else budget
 if A.A!=C.A:raise ValueError("alphabet")
 root=(A.q0,C.q0);R=[root];paths={root:None};E={}
 def path(P,u):
  w=[]
  while P[u] is not None:
   r,a=P[u];w.append(a)
   if r is None:break
   u=r
  return tuple(reversed(w))
 try:
  B.charge("deck_states")
  for r in R:
   V=[]
   for a in A.A:
    B.charge("deck_arcs");u=(A.step(r[0],a),C.step(r[1],a));V.append((a,u))
    if u not in paths:B.charge("deck_states");paths[u]=(r,a);R.append(u)
   E[r]=tuple(V)
  # Nonempty reachability from each possible donor pair s. Every
  # pair (s,r) so reached has root donor p=0 in that same history.
  for s in R:
   Q=[];X={}
   for a,u in E[s]:
    B.charge("deck_reach_arcs")
    if u not in X:X[u]=(None,a);Q.append(u)
   for r in Q:
    B.charge("deck_reach_pairs")
    q,k=r;u,v=s
    if A.W[q][u]*C.W[k][root[1]]!=C.W[k][v]*A.W[q][root[0]]:
     w=path(paths,s);return dict(status="deck_different",history=w+path(X,r),donor=len(w),resource=B.summary())
    for a,u in E[r]:
     B.charge("deck_reach_arcs")
     if u not in X:X[u]=(r,a);Q.append(u)
  return dict(status="deck_equivalent",resource=B.summary())
 except Refused:return dict(status="unresolved",resource=B.summary())

def features(K,route):
 """Nonnegative integer moment rows from actual independent W rows
 (scaled by denominators). Exact signed read coefficients. Or direct
 key histogram with one-hot positive moments for reachable states."""
 R=K.reachable;n=len(R);W=S.Matrix([[K.W[q][s]for s in R]for q in R])
 if route=="direct":
  B=S.eye(n);C=W
 elif route=="rank":
  piv=W.T.rref()[1];B=W[list(piv),:]
  for i in range(B.rows):
   d=lcm(*(int(x.q)for x in B.row(i)));B[i,:]=d*B.row(i)
  # Solve only basis-column minor, exact complete row reconstruction.
  J=B.rref()[1];C=W[:,list(J)]*B[:,list(J)].inv()
  if C*B!=W:raise AssertionError("moment basis")
 else:raise ValueError("counter route")
 # Merge donor tags with identical basis columns. Current q still
 # controls deterministic future state; only old start tags merge.
 D=[];I={};tag={}
 for i,s in enumerate(R):
  z=tuple(int(x)for x in B[:,i])
  if any(x<0 for x in z):raise AssertionError("positive basis update")
  if z not in I:I[z]=len(D);D.append(z)
  tag[s]=I[z]
 return tuple(D),tag,{q:tuple(C[i,:])for i,q in enumerate(R)},B.rows

class Copy:
 def __init__(self,key,K,base,a,b,lengths=None):
  if not isinstance(key,Key)or not ui(K)or not K or not ui(a)or not a or not ui(b):raise ValueError("COPY law")
  p=tuple(map(rat,base));L=(S.S(1),)*K if lengths is None else tuple(map(rat,lengths))
  # Strict positive lengths ensure donor root always eligible and
  # all launch normalizers positive after first byte.
  if len(p)!=len(key.A)or any(x<=0 for x in p)or sum(p)!=1 or len(L)!=K or any(x<=0 for x in L):raise ValueError("proper base/lengths")
  self.key=key;self.K=K;self.base=p;self.a=a;self.b=b;self.lengths=L
 @property
 def common(self):return (self.key.A,self.K,self.base,S.Rational(self.a,self.a+self.b),self.lengths)
 @classmethod
 def psk(cls,M,alphabet,base):
  return cls(Key.library(M.library,tuple(alphabet),M.key_weights()),M.K,base,*M.old.gate)
 def shape(self,route):
  D,tag,C,r=features(self.key,route);A=len(self.key.A);K=self.K;N=sum(A**j for j in range(1,K+1));P=sum(A**j for j in range(K))
  return dict(moment_rows=r,word_count=N,pending=P,registers=r*N+P,tag_classes=len(D),max_moment_increment=max(x for d in D for x in d))
 def state_bound(self,t,route):
  """Named fixed-width moment and recent-tag/raw bits at known horizon
  t. Pending rational posterior limbs and control separate."""
  if not ui(t):raise ValueError("horizon")
  z=self.shape(route);state=z["word_count"]*z["moment_rows"]*(z["max_moment_increment"]*t).bit_length()
  b=(len(self.key.A)-1).bit_length()+(z["tag_classes"]-1).bit_length()
  return state+min(t,self.K-1)*b
 def compile(self,mode="raw",route="direct",budget=None):
  if mode not in ("raw","launch"):raise ValueError("mode")
  B=Budget()if budget is None else budget;k=self.key;A=k.A;K=self.K
  D,tag,coef,r=features(k,route)
  words=[];tails=[()]
  for l in range(1,K+1):
   for w in product(A,repeat=l):
    B.charge("copy_words");words.append(w)
    if l<K:tails.append(w)
  words=tuple(words);tails=tuple(tails);n=r*len(words);m=len(tails)if mode=="raw"else 0
  B.retain("copy_registers",n+m)
  V=tuple(S.Dummy("c"+str(i))for i in range(n+m));W={w:j for j,w in enumerate(words)};T={w:j for j,w in enumerate(tails)};c0=(k.q0,False,())
  B0={a:p for a,p in zip(A,self.base)};g=S.Rational(self.a,self.a+self.b);h=1-g
  @lru_cache(None)
  def launch(c):
   q,started,H=c
   if not started or not self.b:return {w:(B0[w[0]]if len(w)==1 else S.S(0))for w in words}
   z={w:self.lengths[len(w)-1]*sum(coef[q][i]*V[i*len(words)+j]for i in range(r))for j,w in enumerate(words)}
   Z=sum(z.values())
   return {w:(g*B0[w[0]]if len(w)==1 else 0)+h*v/Z for w,v in z.items()}
  @lru_cache(None)
  def counts(c,a):
   q,started,H=c;J=H+((a,tag[q]),);v=list(V[:n])
   for l in range(1,len(J)+1):
    w=tuple(x for x,d in J[-l:]);d=D[J[-l][1]];j=W[w]
    for i,z in enumerate(d):v[i*len(words)+j]+=z
   nxt=(k.step(q,a),True,J[-(K-1):]if K>1 else ())
   return nxt,tuple(v)
  @lru_cache(None)
  def move(c,a):
   P=launch(c);U=[S.S(0)]*len(tails);z=V[n]
   for w,v in P.items():
    if w[0]==a:U[T[w[1:]]]+=z*v
   for j,w in enumerate(tails[1:],1):
    if w[0]==a:U[T[w[1:]]]+=V[n+j]
   d=sum(U)
   return d,tuple(v/d for v in U)
  def output(c):
   return launch(c)if mode=="launch"else {a:move(c,a)[0]for a in A}
  def step(c,a):
   nxt,v=counts(c,a)
   return nxt,v if mode=="launch"else v+move(c,a)[1]
  init=(0,)*n+((1,)+(0,)*(m-1)if m else ())
  M=System(V,A,c0,init,output,step)
  M.copy_layout=dict(route=route,moment_rows=r,words=words,tails=tails if m else (),tag_classes=len(D))
  return M

def certify(A,C,budget=None,route="direct",raw_fallback=True):
 """Projective deck cert works without symbolic count array if common
 base/gate/length. Then affine launch equality (sufficient). If launch
 differs, general rational RAW observer equality is the authority.
 All attempts share named work budget. No search speed claim."""
 B=Budget()if budget is None else budget;attempt=[]
 if A.common==C.common:
  r=projective(A.key,C.key,B);attempt.append(("deck",r["status"]))
  if r["status"]=="deck_equivalent":return dict(status="equivalent",route="deck",attempts=attempt,resource=B.summary())
 try:
  a=A.compile("launch",route,B);c=C.compile("launch",route,B)
  r=compare(a,c,B,"span");attempt.append(("launch",r["status"]))
  if r["status"]=="equivalent":return dict(status="equivalent",route="launch",attempts=attempt,resource=B.summary(),certificate=r["certificate"])
  if not raw_fallback:return dict(status="unresolved",attempts=attempt,resource=B.summary())
  a=A.compile("raw",route,B);c=C.compile("raw",route,B)
  r=compare(a,c,B,"ideal");attempt.append(("raw",r["status"]))
  r["attempts"]=attempt;r["route"]="raw";return r
 except Refused:return dict(status="unresolved",attempts=attempt,resource=B.summary())

def shortest_equivalent(incumbent,candidates,compiler,budget=None,route="direct"):
 """Exact physical-byte minimum *within the supplied finite menu*.
 compiler(code model)->actual Copy law, canonical wire/decoder ABI
 caller trusted. No smaller same-law candidate certified by timeout.
 Includes incumbent; tests only cheaper bytes, full equivalence proof
 authority. No assertion of runtime or all-program minimum.
 """
 B=Budget()if budget is None else budget;z=incumbent.wire();J={}
 for m in candidates:
  w=m.wire()
  if len(w)<len(z):J.setdefault(w,m)
 A=compiler(incumbent);best=incumbent;unresolved=[];tested=[]
 for w,m in sorted(J.items(),key=lambda kv:(len(kv[0]),kv[0])):
  r=certify(A,compiler(m),B,route)
  tested.append((len(w),r["status"],r.get("route")))
  if r["status"]=="equivalent":best=m;break
  if r["status"]!="different":unresolved.append(len(w))
 return dict(model=best,bytes=len(best.wire()),minimum=not any(k<len(best.wire())for k in unresolved),tested=tuple(tested),resource=B.summary())

def histogram_bits(n,m):
 """Exact min fixed-length state bits for one-state uniform K1
 reservoir at externally shared length n, alphabet size m, positive
 gate/reserve. Every count composition is reachable and distinguishable;
 enumerative histogram code attains cardinality (not speed optimum)."""
 if not ui(n)or not ui(m)or m<1:raise ValueError("shape")
 return (comb(n+m-1,m-1)-1).bit_length()
