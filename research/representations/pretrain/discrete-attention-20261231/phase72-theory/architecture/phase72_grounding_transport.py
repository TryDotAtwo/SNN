"""Learned proper transport from lexical latent type to opaque
semantic operation. Shared identity, independent, deterministic and
general CPT actual code. Exact joint raw and conditional answer law."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import gcd,lcm
from functools import reduce
from itertools import product
from time import perf_counter
from phase72_common import Meter,Refused,put,get,field,readfield
from phase72_common import norm,row_wire,row_read,row_terms,ExactCompare,Cap
from phase72_common import pack_ids,unpack_ids,bits
from phase72_grounding_source import QuestionSource,QuestionChart,GapEngine,GapCount,fit_row
from phase72_circuit import aggregate,compare_cancel

def primitive(row):
 r=tuple(row);assert r and min(r)>=0 and any(r)and all(isinstance(x,int)for x in r)
 d=reduce(gcd,r);return tuple(x//d for x in r)
def rational_row(p):
 p=tuple(map(F,p));assert min(p)>=0 and any(p);d=1
 for x in p:d=lcm(d,x.denominator)
 return primitive(tuple(int(x*d)for x in p))
def onehot(row):
 return next((i for i,x in enumerate(row)if x),None)if sum(x>0 for x in row)==1 else None

class Transport:
 """CPT1 exact proper conditional rows C(semantic op V | lexical U).
 Canonical primitive integer tickets encode current law, no hidden
 denominator precision. Actual best of identity/independent/map/dense/
 dictionary alias representations, not arbitrary code optimum."""
 def __init__(self,rows):
  self.rows=tuple(primitive(r)for r in rows)
  if not self.rows or any(len(r)!=len(self.rows[0])for r in self.rows):raise ValueError('CPT dimensions')
  self.U=len(self.rows);self.V=len(self.rows[0]);self.P=tuple(norm(r)for r in self.rows)
 def wire(self):
  U,V=self.U,self.V;R=self.rows;h=b'CPT1'+put(U)+put(V);A=[h+b'\3'+b''.join(row_wire(r)for r in R)]
  I=tuple(onehot(r)for r in R)
  if U==V and I==tuple(range(U)):A.append(h+b'\0')
  if all(r==R[0]for r in R):A.append(h+b'\1'+row_wire(R[0]))
  if all(i is not None for i in I):A.append(h+b'\2'+pack_ids(I,V))
  W=tuple(sorted(set(R),key=row_wire));A.append(h+b'\4'+put(len(W))+b''.join(row_wire(r)for r in W)+pack_ids(tuple(W.index(r)for r in R),len(W)))
  return min(A,key=lambda x:(len(x),x))
 @classmethod
 def read(cls,z):
  assert z[:4]==b'CPT1';U,p=get(z,4);V,p=get(z,p);k=z[p];p+=1;assert U>0 and V>0
  if k==0:assert U==V;R=tuple(tuple(int(i==j)for j in range(V))for i in range(U))
  elif k==1:r,p=row_read(z,p,V);R=(r,)*U
  elif k==2:
   I,p=unpack_ids(z,p,U,V);R=tuple(tuple(int(i==j)for j in range(V))for i in I)
  elif k==3:
   A=[]
   for _ in range(U):r,p=row_read(z,p,V);A.append(r)
   R=tuple(A)
  elif k==4:
   n,p=get(z,p);A=[]
   for _ in range(n):r,p=row_read(z,p,V);A.append(r)
   I,p=unpack_ids(z,p,U,n);R=tuple(A[i]for i in I)
  else:raise ValueError('CPT tag')
  M=cls(R);assert p==len(z)and M.wire()==z;return M
 def marginal(self,p):
  return tuple(sum((x*r[v]for x,r in zip(p,self.P)),F(0))for v in range(self.V))
 def fit(self,C,cmp,meter,deadline,independent=False,total=None):
  if independent:
   N=tuple(sum((C[u,v]for u in range(self.U)),F(0))for v in range(self.V))
   # Actual declared common row total; default first row's decoded
   # total is one offered precision, not universal optimum.
   t=self.rows[0]
   if total is not None and total!=sum(t):
    from phase72_common import ticket_fit
    q=ticket_fit(N,total,cmp,False,None,meter,deadline)
    if q is None:return None
   else:q=fit_row(t,N,cmp,meter,deadline)
   return Transport((q,)*self.U)
  return Transport(tuple(fit_row(t,(C[u,v]for v in range(self.V)),cmp,meter,deadline)for u,t in enumerate(self.rows)))
 def qterms(self,C):return tuple((self.P[u][v],n)for (u,v),n in C.items()if n)

class MixtureLaw:
 """Exact mixture of proper finite raw laws, fixed at causal prefix.
 Only actual supplied proper provider laws; no target selection."""
 def __init__(self,weights,laws):
  self.weights=tuple(map(F,weights));self.laws=tuple(laws)
  if len(self.weights)!=len(self.laws)or not self.weights or min(self.weights)<0 or sum(self.weights)!=1:raise ValueError('proper mixture')
 def mass(self,w,kind):return sum((p*F(L.mass(w,kind))for p,L in zip(self.weights,self.laws)if p),F(0))

class PointLaw:
 def __init__(self,w):self.w=bytes(w)
 def mass(self,x,kind):
  if kind=='stop':return F(x==self.w)
  if kind=='prefix':return F(self.w.startswith(x))
  raise ValueError('event')

class DMAdapter:
 """Actual Phase69 opaque op renderer, source-only. Does not call
 lexical tree lookup. Full proper conditional answer law via caller
 supplied stopped base/source scorer; root raw renewal emitter may
 instead consume word offers with unavailable mass -> literal."""
 def __init__(self,M,suffix=b''):self.M=M;self.suffix=bytes(suffix)
 def words(self,q):
  M=self.M;v=M.G.question(q)
  if v is None:return (None,)*len(M.ops)
  t,x,y=v;a,b=M.val(x),M.val(y);R=[]
  for op in M.decoded_ops:
   w=M.render(op.predict(a,b));R.append(None if w is None else w+self.suffix)
  return tuple(R)
 def laws(self,q,base):
  g=F(self.M.gate[1],sum(self.M.gate));return tuple(base if w is None else MixtureLaw((1-g,g),(base,PointLaw(w)))for w in self.words(q))
 def offers(self,q,weights):
  """For root existing single launch raw renewal. Return native word
  subdistribution and missing mass (literal fallback), not normalize
  away unavailable ops. Existing actual gate applied once by caller."""
  A=Counter()
  assert len(weights)==len(self.M.ops)and min(weights)>=0 and sum(weights)==1
  for w,p in zip(self.words(q),weights):
   if w is not None and p:A[w]+=p
  return dict(A),1-sum(A.values())

@dataclass(frozen=True)
class Record:
 q:bytes
 a:bytes
 base_q:object # frozen proper raw question law from prior observable context
 answers:tuple # proper per-op answer laws selected from q only

@dataclass
class Evidence:
 q:F
 joint:F
 lexical:tuple
 op:tuple # q-only posterior semantic operation
 joint_uv:tuple
 modes:tuple
 typed_u:tuple # joint posterior U and typed question source branch
 answer_v:tuple
 chart:object

class Grounding:
 """GOP1 joint proper raw question lexical type -> learned opaque op.
 Common q background arm independent of U/V; typed q structured
 source. Actual operation/answer provider and common base CP external
 and paid. No hidden operation labels."""
 def __init__(self,prior,transport,modes,source=None):
  self.prior=tuple(prior);self.T=transport;self.modes=tuple(modes);self.source=source
  if len(self.prior)!=transport.U or min(self.prior)<0 or not any(self.prior)or len(self.modes)!=2 or min(self.modes)<0 or not self.modes[0]or any(not isinstance(x,int)for x in self.prior+self.modes):raise ValueError('grounding prior/reserve')
  if source is None and self.modes[1]or source is not None and source.H!=transport.U:raise ValueError('typed source')
  self.pi=norm(self.prior);self.g=norm(self.modes)[1]
 def wire(self):
  return b'GOP1'+field(self.T.wire())+row_wire(self.prior)+row_wire(self.modes)+(b'\0'if self.source is None else b'\1'+field(self.source.wire()))
 @classmethod
 def read(cls,z):
  assert z[:4]==b'GOP1';w,p=readfield(z,4);T=Transport.read(w)
  r,p=row_read(z,p,T.U);g,p=row_read(z,p,2);k=z[p];p+=1;assert k in(0,1);S=None
  if k:w,p=readfield(z,p);S=QuestionSource.read(w)
  M=cls(r,T,g,S);assert p==len(z)and M.wire()==z;return M
 @classmethod
 def off(cls,op_prior):return cls((1,),Transport((tuple(op_prior),)),(1,0),None)
 def compact(self):
  if not self.g:
   X=Grounding.off(rational_row(self.T.marginal(self.pi)))
   if len(X.wire())<=len(self.wire()):return X
  return self
 def q_evidence(self,q,base,engine=None,kind='stop',retain=False,meter=None,deadline=float('inf')):
  b=F(base.mass(q,kind));assert 0<=b<=1
  C=None
  if self.g:
   C=QuestionChart(self.source,q,engine,kind=='prefix',retain,meter,deadline)
   L=C.stop if kind=='stop'else C.prefix
  else:L=(F(0),)*self.T.U
  Q=tuple(p*((1-self.g)*b+self.g*x)for p,x in zip(self.pi,L));z=sum(Q,F(0))
  return b,L,Q,z,C
 def posterior(self,q,base,engine=None,kind='stop',meter=None,deadline=float('inf')):
  b,L,Q,z,C=self.q_evidence(q,base,engine,kind,False,meter,deadline)
  if not z:return None
  u=tuple(x/z for x in Q);return z,u,self.T.marginal(u)
 def answer_law(self,q,base,answers,engine=None,meter=None,deadline=float('inf')):
  P=self.posterior(q,base,engine,'stop',meter,deadline)
  return None if P is None else MixtureLaw(P[2],answers)
 def evidence(self,r,engine=None,retain=False,meter=None,deadline=float('inf')):
  assert len(r.answers)==self.T.V
  b,L,Q,z,C=self.q_evidence(r.q,r.base_q,engine,'stop',retain,meter,deadline)
  if not z:return None
  A=tuple(F(p.mass(r.a,'stop'))for p in r.answers);assert all(0<=x<=1 for x in A)
  U,V=self.T.U,self.T.V
  X=tuple(tuple(self.pi[u]*self.T.P[u][v]*A[v]for v in range(V))for u in range(U))
  R=tuple(tuple(X[u][v]*((1-self.g)*b+self.g*L[u])for v in range(V))for u in range(U));Y=sum((sum(r)for r in R),F(0))
  if not Y:return None
  uv=tuple(tuple(x/Y for x in r)for r in R);tu=tuple(self.g*L[u]*sum(X[u],F(0))/Y for u in range(U));mc=(1-sum(tu),sum(tu))
  av=tuple(sum((uv[u][v]for u in range(U)),F(0))for v in range(V));q_u=tuple(x/z for x in Q);q_v=self.T.marginal(q_u)
  assert sum(q_v)==sum(av)==sum(mc)==1
  return Evidence(z,Y,q_u,q_v,uv,mc,tu,av,C)

@dataclass
class Counts:
 prior:Counter
 cpt:Counter
 mode:Counter
 gap:dict
 num:dict
 op:Counter
 marked:dict|None=None

def collect(M,records,engine=None,meter=None,deadline=float('inf'),marked=False):
 """Exact full raw paired posterior, no op labels. Typed question
 block/word credit weighted by BOTH observed q and actual raw a.
 Semantic program provider can consume nonnegative answer_v counts."""
 m=meter if meter is not None else Meter();E=engine if engine is not None else GapEngine(m,deadline);B=Counter();C=Counter();G=Counter();O=Counter();A=Counter();N=defaultdict(Counter);J=Counter();Z=[]
 for i,r in enumerate(records):
  if perf_counter()>=deadline:raise Refused('deadline')
  V=M.evidence(r,E,True,m,deadline)
  if V is None:raise ValueError('impossible paired observation')
  Z.append(V)
  for u,row in enumerate(V.joint_uv):
   for v,p in enumerate(row):C[u,v]+=p;B[u]+=p;O[v]+=p
  for j,p in enumerate(V.modes):G[j]+=p
  if V.chart is not None and any(V.typed_u):
   if marked:
    g,n=V.chart.credit(tuple(F(x>0)for x in V.typed_u),True)
    R=tuple(tuple(p*V.typed_u[h]/sum(row)if sum(row)else F(0)for p in row)for h,row in enumerate(V.joint_uv))
    for (bank,w,h),x in g.items():
     A[bank,w,h]+=x*V.typed_u[h]
     for v,y in enumerate(R[h]):
      if y:J[bank,w,h,v]+=x*y
    for (bank,h),c in n.items():
     for k,x in c.items():N[bank][k]+=x*V.typed_u[h]
   else:
    g,n=V.chart.credit(V.typed_u);A.update(g)
    for k,c in n.items():N[k].update(c)
  V.chart=None # aggregated all-use source credit; don't retain raw traces free
 L={}
 for (bank,w,h),n in A.items():
  if not n:continue
  r=E.record(bank,w);L.setdefault(bank,GapCount.empty()).add(r.credit(h),n)
 K=None
 if marked:
  K={}
  for (bank,w,h,v),n in J.items():
   if n:
    m.add('marked_lexical_invocations');K.setdefault((bank,h,v),GapCount.empty()).add(E.record(bank,w).credit(h),n)
 return Counts(B,C,G,L,N,O,K),tuple(Z)

def mode_fit(old,N,cmp):
 """Fixed actual ticket total, background reserve at least one,
 typed can0. Exact concave integer optimum incl unchanged fallback."""
 D=sum(old);a,b=map(F,N);W=a+b
 if not W:return old
 x=F(D)*b/W;j=x.numerator//x.denominator;V={(D-k,k)for k in(max(0,min(D-1,j)),max(0,min(D-1,j+1)))}|{old}
 best=old
 for t in V:
  if cmp(row_terms(t,N),0,row_terms(best,N),0)>0:best=t
 return best

def fit(M,C,cmp=None,meter=None,deadline=float('inf'),return_terms=False):
 """Exact fixed-denominator row M-step proposals; shared code routes
 may change actual price, compare WHOLE expected complete score and
 actual CP, retain old if negative. Not global paid architecture M
 optimum; direct transport menu separate. Full raw replay caller."""
 cmp=cmp if cmp is not None else ExactCompare();P=fit_row(M.prior,(C.prior[u]for u in range(M.T.U)),cmp,meter,deadline);G=mode_fit(M.modes,(C.mode[i]for i in range(2)),cmp);T=M.T.fit(C.cpt,cmp,meter,deadline)
 oldG={k:k for k in set(M.source.gaps)}if M.source is not None else{};oldN={k:k for k in set(M.source.nums)}if M.source is not None else{}
 newG={k:k.fit(C.gap.get(k,GapCount.empty()),cmp,meter,deadline)for k in oldG};newN={k:k.fit(C.num.get(k,Counter()),cmp,meter,deadline)for k in oldN}
 def terms(p,t,g,A,B):
  R=list(row_terms(p,tuple(C.prior[u]for u in range(M.T.U))))+list(t.qterms(C.cpt))+list(row_terms(g,tuple(C.mode[i]for i in range(2))))
  for k,v in C.gap.items():R.extend(A[k].qterms(v))
  for k,v in C.num.items():
   x=B[k]
   for (s,i),n in v.items():
    if n:R.append((x.P[s][i],n))
  return tuple(R)
 best=M;b=terms(M.prior,M.T,M.modes,oldG,oldN);oldq=b;fee=len(M.wire())
 # Distinct possible effects on actual shared CPT/source wire; do not
 # reject useful source update merely because another increases code.
 for src,op in ((True,False),(False,True),(True,True)):
  A,B=(newG,newN)if src else(oldG,oldN);p,g=(P,G)if src else(M.prior,M.modes);t=T if op else M.T
  if M.source is None:S=None
  else:S=QuestionSource(tuple(A[k]for k in M.source.gaps),tuple(B[k]for k in M.source.nums))
  X=Grounding(p,t,g,S);q=terms(p,t,g,A,B);f=len(X.wire())
  if compare_cancel(cmp,q,f,b,fee)>0:best=X;b=q;fee=f
 X=best.compact()
 return (X,b,oldq)if return_terms else X

def paired_compare(A,feeA,B,feeB,conditional=False,cmp=None):
 """Exact comparison of actual raw paired or conditional answer NLL.
 Conditional = log joint − log q; cross-multiply, no signed-count
 approximations. Both lists actual same raw records."""
 cmp=cmp if cmp is not None else ExactCompare()
 X=tuple((r.joint,F(1))for r in A);Y=tuple((r.joint,F(1))for r in B)
 if conditional:X+=tuple((r.q,F(1))for r in B);Y+=tuple((r.q,F(1))for r in A)
 return compare_cancel(cmp,X,feeA,Y,feeB)


def neutral_split(M,u,d,C=None):
 """Clone lexical source type, split its JOINT lexical/semantic
 prior tickets across op outputs. π_u C_uv preserved exactly,
 same whole raw paired law, but answer posterior distinguishes clones.
 If marked actual old posterior supplied, reuse ALL latent credits."""
 c=M.T.rows[u];d=tuple(d);assert len(d)==len(c)and all(isinstance(x,int)and 0<=x<=y for x,y in zip(d,c))and 0<sum(d)<sum(c)
 alpha=F(sum(d),sum(c));P=list(M.pi);P[u]*=1-alpha;P.append(M.pi[u]*alpha)
 R=list(M.T.rows);R[u]=tuple(x-y for x,y in zip(c,d));R.append(d);T=Transport(R)
 if M.source is None:S=None;D={}
 else:S,D=M.source.split(u)
 X=Grounding(rational_row(P),T,M.modes,S)
 if C is None:return X
 if C.marked is None:raise ValueError('actual marked lexical posterior required')
 n=M.T.U;rho=tuple(F(x,y)if y else F(0)for x,y in zip(d,c));B=Counter(C.cpt)
 for v,r in enumerate(rho):
  z=r*C.cpt[u,v];B[u,v]-=z;B[n,v]+=z
 P=Counter()
 for (h,v),z in B.items():P[h]+=z
 G={}
 for k,a in C.gap.items():
  Q=GapCount.empty();Q.add(a,1)
  for v,r in enumerate(rho):
   Z=C.marked.get((k,u,v))
   if not r or Z is None:continue
   for (h,j),x in Z.lex.items():
    assert h==u;Q.lex[u,j]-=r*x;Q.lex[n,j]+=r*x
   for (j,h,l),x in Z.gate.items():
    assert h==u;Q.gate[j,u,l]-=r*x;Q.gate[j,n,l]+=r*x
  assert min(Q.lex.values(),default=0)>=0 and min(Q.gate.values(),default=0)>=0
  G[D[k]]=Q
 return X,Counts(P,B,Counter(C.mode),G,C.num,Counter(C.op),None)

@dataclass
class SplitResult:
 status:str
 best:Grounding
 key:object
 checked:int
 numerator:tuple
 denominator:tuple
 work:dict

def split_search(M,C,types=None,soft=False,allocations=None,wire_cap=None,deadline=float('inf'),cmp=None,limits=None):
 """One neutral semantic-conditioned lexical type birth and exact
 complete-data fit per declared allocation. Certified paid Jensen
 improvement vs ORIGINAL identical raw law, not global raw optimum.
 All old marked source credits reused, no chart replays per birth."""
 from itertools import product
 cmp=cmp if cmp is not None else ExactCompare();m=Meter(limits);best=M;b=();d0=();fee=len(M.wire());key=None;checked=0;status='complete offered Jensen proposals'
 try:
  for u in (range(M.T.U)if types is None else types):
   c=M.T.rows[u]
   R=allocations[u]if allocations is not None else product(*(range(x+1)if soft else tuple(sorted({0,x}))for x in c))
   for a in R:
    if perf_counter()>=deadline:raise Refused('deadline')
    a=tuple(a)
    if not 0<sum(a)<sum(c):continue
    m.add('neutral_type_births');X,A=neutral_split(M,u,a,C);Y,q,p=fit(X,A,cmp,m,deadline,True);f=len(Y.wire());checked+=1
    if wire_cap is not None and f>wire_cap:continue
    # All neutral lifted models have same original raw law, but
    # complete-data entropies differ: compare Q DELTAS, not raw Qs.
    if compare_cancel(cmp,q+d0,f,b+p,fee)>0:best=Y;b=q;d0=p;fee=f;key=(u,a)
 except (Refused,Cap):status='unresolved resource/deadline'
 return SplitResult(status,best,key,checked,b,d0,dict(m.count))


class FirstDelimiterLaw:
 """Exact common raw question/answer base stopped at actual delimiter.
 Caller supplies immutable initial state and exact causal byte law
 step(state,byte)->(probability,newstate). Proper finite-string law
 REQUIRES first delimiter hit a.s. (e.g. uniform positive hazard).
 No fabricated renormalization or raw frame double-count."""
 def __init__(self,initial,step,delimiter=10):
  if not 0<=delimiter<256:raise ValueError('delimiter')
  self.initial=initial;self.step=step;self.delimiter=delimiter
 def mass(self,w,kind):
  if kind not in('prefix','stop'):raise ValueError('event')
  if self.delimiter in w:return F(0)
  s=self.initial;p=F(1)
  for c in w:
   q,s=self.step(s,c);q=F(q);assert 0<=q<=1;p*=q
   if not p:return F(0)
  if kind=='stop':
   q,_=self.step(s,self.delimiter);q=F(q);assert 0<=q<=1;p*=q
  return p

def frame_compatible(source,forbidden=(10,)):
 """For declared raw byte frame delimiter, typed q generator must
 exclude it. Common stopped base/provider contract separately."""
 F0=set(forbidden)
 return all(not(F0&g.allowed)for g in source.gaps)and all(not(F0&set(n.D))and n.sign not in F0 and n.point not in F0 for n in source.nums)
