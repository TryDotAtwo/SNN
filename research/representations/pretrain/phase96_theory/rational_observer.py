"""Finite-control rational observer equality, including all futures.
Legal states/denominator totality are caller-proved; no finite-Hankel
or bounded raw-length assumption. Exact QQ symbolic reference.
"""
from collections import defaultdict,deque,Counter
from fractions import Fraction
from math import prod,comb
import sympy as S

class Refused(RuntimeError):pass

class Budget:
 """Named logical work/shape limits. Symbolic expansion/Groebner
 interneals and rational limbs are NOT a hard wall/RAM bound."""
 def __init__(self,limits=None):
  self.limits={}if limits is None else dict(limits);self.count=Counter();self.peak=Counter()
 def charge(self,k,n=1):
  v=self.count[k]+n
  if k in self.limits and v>self.limits[k]:raise Refused(k)
  self.count[k]=v
 def retain(self,k,n):
  if k in self.limits and n>self.limits[k]:raise Refused(k)
  self.peak[k]=max(self.peak[k],n)
 def summary(self):return dict(work=dict(self.count),peak=dict(self.peak))

def rat(x):
 if isinstance(x,bool)or isinstance(x,float):raise ValueError("exact rational")
 y=S.sympify(x)
 if y.is_Rational is not True:raise ValueError("QQ rational")
 return y

def expr(x,V):
 if isinstance(x,bool)or isinstance(x,float):raise ValueError("exact expression")
 e=S.sympify(x)
 if not e.free_symbols<=set(V)or e.has(S.Float):raise ValueError("rational expression variables")
 a,b=S.fraction(S.cancel(e));S.Poly(a,*V,domain=S.QQ);q=S.Poly(b,*V,domain=S.QQ)
 if q.is_zero:raise ValueError("zero symbolic denominator")
 return a/b

def num(x,V,B):
 B.charge("numerator_calls");a,b=S.fraction(S.cancel(x))
 p=S.Poly(a,*V,domain=S.QQ)
 if S.Poly(b,*V,domain=S.QQ).is_zero:raise ValueError("zero denominator")
 if not p.is_zero:
  p=p.monic();B.retain("polynomial_terms",len(p.terms()));B.retain("polynomial_degree",int(p.total_degree()))
 return p

class System:
 """Known finite public control, deterministic step by (control,input).
 Output and register updates rational in fixed register variables.
 Initial may be symbolic-family None. All actions total on claimed
 legal states; no hidden data-dependent real-register branch here."""
 def __init__(self,variables,actions,control,initial,output,step):
  V=tuple(variables);A=tuple(actions)
  if not V or any(not isinstance(x,S.Symbol)for x in V)or len(set(V))!=len(V)or not A or len(set(A))!=len(A):raise ValueError("system ABI")
  self.V=V;self.A=A;self.c0=control;self.initial=None if initial is None else tuple(map(rat,initial));self.output=output;self.step=step
  if self.initial is not None and len(self.initial)!=len(V):raise ValueError("initial length")
 def out(self,c):
  return {k:expr(v,self.V)for k,v in self.output(c).items()}
 def trans(self,c,a):
  d,v=self.step(c,a);v=tuple(v)
  if len(v)!=len(self.V):raise ValueError("update shape")
  return d,tuple(expr(x,self.V)for x in v)

def eval_expr(e,V,z):
 v=e.xreplace(dict(zip(V,z)))
 return rat(S.cancel(v))

def evaluate(M,history=(),start=None):
 c,z=(M.c0,M.initial)if start is None else start
 if z is None:raise ValueError("concrete initial state required")
 z=tuple(map(rat,z))
 for a in history:
  if a not in M.A:raise ValueError("action")
  c,T=M.trans(c,a);z=tuple(eval_expr(e,M.V,z)for e in T)
 return c,z,{k:eval_expr(e,M.V,z)for k,e in M.out(c).items()}

class Pair:
 """Reachable finite control graph, shared raw action alphabet.
 No inferred legality from symbolic expression alone."""
 def __init__(self,A,C,budget=None,controls=None):
  if A.A!=C.A:raise ValueError("same raw action alphabet")
  self.A=A;self.C=C;self.B=Budget()if budget is None else budget;B=self.B
  self.V=tuple(S.Dummy("r"+str(i))for i in range(len(A.V)+len(C.V)))
  n=len(A.V);LA=dict(zip(A.V,self.V[:n]));LC=dict(zip(C.V,self.V[n:]));self.n=n
  self.initial=None if controls is not None or A.initial is None or C.initial is None else A.initial+C.initial
  self.c0=(A.c0,C.c0)if controls is None else tuple(controls)
  self.controls=[];self.index={};self.outputs=[];self.prev=defaultdict(list);self.edges=[]
  def admit(c):
   if c not in self.index:
    B.charge("controls");self.index[c]=len(self.controls);self.controls.append(c)
   return self.index[c]
  admit(self.c0)
  for i,(a,c) in enumerate(self.controls):
   l=A.out(a);r=C.out(c);p=[]
   for k in sorted(set(l)|set(r),key=repr):
    z=l.get(k,S.S(0)).xreplace(LA)-r.get(k,S.S(0)).xreplace(LC)
    p.append((k,num(z,self.V,B)))
   self.outputs.append(tuple(p))
   for x in A.A:
    B.charge("edges");u,L=A.trans(a,x);v,R=C.trans(c,x);j=admit((u,v))
    T=tuple(t.xreplace(LA)for t in L)+tuple(t.xreplace(LC)for t in R)
    D=dict(zip(self.V,T));self.edges.append((i,x,j,D));self.prev[j].append((i,x,D))
  self.controls=tuple(self.controls)
 def affine_degree(self):
  for i,x,j,T in self.edges:
   for p in T.values():
    self.B.charge("affine_checks")
    try:q=S.Poly(p,*self.V,domain=S.QQ)
    except S.PolynomialError:return None
    if not q.is_zero and q.total_degree()>1:return None
  return max((int(p.total_degree())for R in self.outputs for k,p in R if not p.is_zero),default=0)

class Certificate:
 """Generators are real finite-word discrepancy numerators, not
 arbitrary Groebner basis polynomials. At closure their zero tests
 characterize all future output equality at legal concrete states."""
 def __init__(self,P,G,method,closed,witness=None):
  self.P=P;self.G=tuple(tuple(v)for v in G);self.method=method;self.closed=closed;self.first_witness=witness
 def panel(self,control=0):
  return tuple((w,k)for p,w,k in self.G[control])
 def witness(self,point=None,control=0):
  z=self.P.initial if point is None and control==0 else None if point is None else tuple(map(rat,point))
  if z is None or len(z)!=len(self.P.V):raise ValueError("state point")
  for p,w,k in self.G[control]:
   if eval_expr(p.as_expr(),self.P.V,z)!=0:return (w,k)
  return None
 def equivalent(self,point=None,control=0):
  w=self.witness(point,control)
  return False if w is not None else True if self.closed else None

def closure(P,method="auto",early=True):
 """All future comparison. Affine route exact finite polynomial span;
 general rational route strict ascending polynomial ideals over QQ.
 Any refusal returns partial witness panel, never certifies equality."""
 B=P.B;V=P.V;n=len(P.controls);G=[[]for _ in range(n)];Q=deque();bases=[None]*n;rows=[{}for _ in range(n)];closed=False;found=None
 if method not in ("auto","span","ideal"):raise ValueError("route")
 try:
  degree=P.affine_degree()if method!="ideal"else None
  m="span"if degree is not None else "ideal"
  if method=="span"and degree is None:raise ValueError("nonaffine transition")
  def add(c,p,w,k):
   nonlocal found
   if p.is_zero:return
   B.charge("membership_tests")
   if m=="span":
    d=dict(p.terms());R=rows[c]
    while d:
     a=max(d)
     if a not in R:break
     v=d[a]
     for z,b in R[a].items():
      x=d.get(z,0)-v*b
      if x:d[z]=x
      elif z in d:del d[z]
    if not d:return
    a=max(d);v=d[a];R[a]={z:b/v for z,b in d.items()}
   else:
    q=bases[c]
    if q is not None and q.reduce(p.as_expr())[1]==0:return
   B.charge("generators");G[c].append((p,w,k));Q.append((c,p,w,k))
   B.retain("witness_length",len(w))
   if c==0 and P.initial is not None and eval_expr(p.as_expr(),V,P.initial)!=0:
    found=(w,k)
    if early:return
   if m=="ideal":
    B.charge("groebner_calls")
    bases[c]=S.groebner([z.as_expr()for z,u,k0 in G[c]],*V,domain=S.QQ,order="grevlex")
    B.retain("groebner_terms",sum(len(z.terms())for z in bases[c].polys))
  for c,R in enumerate(P.outputs):
   for k,p in R:
    add(c,p,(),k)
    if early and found is not None:return Certificate(P,G,m,False,found)
  while Q:
   c,p,w,k=Q.popleft()
   for a,x,T in P.prev[c]:
    B.charge("pullbacks");z=num(p.as_expr().xreplace(T),V,B)
    add(a,z,(x,)+w,k)
    if early and found is not None:return Certificate(P,G,m,False,found)
  closed=True
 except Refused:
  m=locals().get("m",method)
 return Certificate(P,G,m,closed,found)

def compare(A,C,budget=None,method="auto",early=True,controls=None):
 B=Budget()if budget is None else budget
 try:P=Pair(A,C,B,controls)
 except Refused:return dict(status="unresolved",certificate=None,resource=B.summary())
 cert=closure(P,method,early)
 z=cert.equivalent()if P.initial is not None else None
 result="different"if z is False else "equivalent"if z is True else "predicate"if cert.closed else"unresolved"
 return dict(status=result,certificate=cert,witness=cert.witness()if P.initial is not None else None,resource=B.summary())
