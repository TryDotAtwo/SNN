"""Observation-conditioned shared-row first-return DAG for SPX1.

No gate/rate prior and no raw parser. This consumes the actual PST Tape.
Only deterministic runs are contracted: every fixed stochastic branch
and every offered shared-row opportunity remains a positive edge node.
The source oracle is a relaxation with per-occurrence destination
choice, NOT the candidate model deployed on new histories.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from stochastic_pst import Model,primitive,ticks,Refused
from reciprocal_scaled import Lane,Interval,ZERO,ONE,ceil_log2
Z=Interval(ZERO,ZERO)
I=Interval(ONE,ONE)

def positive(x,p):return Interval.exact(x,p)
def add(a,b,p):
 if not a.hi.n:return b
 if not b.hi.n:return a
 return a.add(b,p)
def mul(a,b,p):
 if not a.hi.n or not b.hi.n:return Z
 if a==I:return b
 if b==I:return a
 return a.mul(b,p)
def maxlane(A):
 R=None
 for x in A:
  if R is None or x.cmp(R)>0:R=x
 if R is None:raise ValueError("nonempty alternatives")
 return R
def lt(a,b):return a.cmp(b)<0
def lane_ticks(x,b):
 if not x.n:raise ValueError("positive likelihood")
 lo,hi=ticks(F(x.n,x.d),b);k=x.e*(1<<b);return lo+k,hi+k
def ratio_ticks(a,b,bits):
 if not a.lo.n or not b.lo.n:raise ValueError("positive raw law")
 return lane_ticks(a.lo.div(b.hi),bits)[0],lane_ticks(a.hi.div(b.lo),bits)[1]
def sumI(A,p):
 R=Z
 for x in A:R=add(R,x,p)
 return R

def precision(N,docs,K,delta):
 """Sufficient mantissa for the scaled likelihood ratio arithmetic
 contribution per endpoint, not log-conversion/ticket uncertainty.
 delta is requested whole-source log2 error allowance (actual units).
 """
 d=F(delta)
 if min(N,docs)<0 or K<1 or d<=0:raise ValueError("error contract")
 C=max(1,2*(K+8)*(N+docs))
 return max(2,2+ceil_log2(F(C,d)))

@dataclass(frozen=True)
class Sight:
 # Actual public action per byte, deterministic state trace or None.
 actions:tuple
 states:tuple|None
 first:tuple # (shared row key, earliest index, old suffix NLL upper ticks)
 nll:int

class Source:
 """Immutable actual causal atoms, source upper and first-effect index.
 Unknown old latent states use exact positive reachable support and
 min observed emission for a SAFE NLL upper; not a hidden state label.
 """
 def __init__(self,tape,old,bits,work):
  self.tape=tape;self.old=Model.wrap(old);self.bits=bits;self.W=work
  if tape.base!=self.old.base or type(bits)is not int or bits<0:raise ValueError("actual base/precision")
  self.old_wire=self.old.wire();self.inc_wire=self.old.inc.wire();work.charge(1,0,"spx_incumbent_code")
  self.det=not any(len(A)!=1 for A in self.old.over.values());self.S=[];self.index=defaultdict(dict);self.bound=defaultdict(int);self.nll=0;self.records=0
  ac={};nc={}
  for d,D in enumerate(tape.docs):
   A=[];T=[];R=[];loss=[];support={0};nr=0
   for i,(l,c) in enumerate(D):
    k=(l,c)
    if k not in ac:ac[k]=self.old.action_id(l,c)
    a=ac[k];base=tape.P[k];A.append(a)
    if self.det:T.append(next(iter(support)))
    # Exact positive support is enough for first-effect admission.
    # Min per-state emission gives upper NLL if old hidden posterior
    # is not deterministic; all states are observed-byte compatible
    # due to the positive literal reserve.
    n=0;dest=set();keys=[]
    for s in sorted(support):
     m=(s,l,c)
     if m not in nc:nc[m]=ticks(1/self.old.inc.rows[s].prob(base,c),bits)[1]
     n=max(n,nc[m])
     if i+1<len(D):keys.append((a,s))
     row=self.old.row(a,s);dest.update(j for j,w in row)
     work.charge(1+len(row),self.records+len(A)+len(T)+len(loss)+nr+len(ac)+len(nc)+len(dest),"spx_old_support")
    R.append(tuple(keys));nr+=len(keys);loss.append(n);support=dest
   # Earliest occurrence BEFORE final emission; raw effect starts only
   # after that byte, so suffix loss excludes its emission.
   F0={};suf=0
   for i in range(len(D)-1,-1,-1):
    for key in R[i]:F0[key]=(i,suf)
    suf+=loss[i]
   self.nll+=suf
   for key,(i,hi) in F0.items():self.index[key][d]=(i,hi);self.bound[key]+=hi
   f=tuple((key,i,h)for key,(i,h)in sorted(F0.items()))
   self.S.append(Sight(tuple(A),tuple(T)if self.det else None,f,suf))
   self.records+=len(A)+len(T)+3*len(f);work.charge(0,self.records+len(ac)+len(nc),"spx_source_index")
  self.S=tuple(self.S)
  work.charge(0,self.records+len(ac)+len(nc),"spx_source_index_final")
 def effects(self,groups):
  D={}
  for key in groups:
   for d,(i,hi) in self.index.get(key,{}).items():
    o=D.get(d)
    if o is None or i<o[0]:D[d]=(i,hi)
  return D
 def upper(self,groups):return sum(h for i,h in self.effects(groups).values())
 def wire_cap(self):
  # Any STRICT positive paid edit has raw gain <= old raw NLL.
  return len(self.old_wire)+self.nll//(8*(1<<self.bits))

@dataclass(frozen=True)
class Edge:
 j:int
 child:int
 weight:Interval
@dataclass(frozen=True)
class Node:
 group:int # -1 fixed positive sum; >=0 shared row
 edges:tuple
@dataclass(frozen=True)
class Root:
 doc:int
 begin:int
 end:int
 child:int
 weight:Interval
@dataclass(frozen=True)
class Forecast:
 nodes:int
 edges:int
 atom_state_work:int
 retained_records:int

class Domain:
 def __init__(self,S,groups):
  # groups: dict (actual shared action,state) -> destination offer set.
  # Incumbent support included so same graph can score old reference.
  self.S=S;M=S.old;A=[]
  for (a,s),D in sorted(groups.items()):
   D=tuple(sorted(set(D)))
   if not 0<=a<len(M.inc.ops)or not 0<=s<M.K or not D or any(type(j)is not int or not 0<=j<M.K for j in D)or not {j for j,w in M.row(a,s)}<=set(D):raise ValueError("coherent row domain")
   A.append(((a,s),D))
  if not A:raise ValueError("nonempty row edit")
  self.keys=tuple(k for k,d in A);self.dst=tuple(d for k,d in A);self.ids={k:i for i,k in enumerate(self.keys)}
  self.effects=S.effects(self.keys);self.upper=self.effects.upper if hasattr(self.effects,'upper') else sum(h for i,h in self.effects.values())
  self.old=tuple(M.row(*k)for k in self.keys)
 def check(self,rows):
  from stochastic_pst import int_rows
  rows=tuple(rows)
  if len(rows)!=len(self.keys):raise ValueError("all tied rows")
  rows=tuple(int_rows(A,self.S.old.K)for A in rows)
  if any(not {j for j,w in A}<=set(D)for A,D in zip(rows,self.dst)):raise ValueError("row outside offered domain")
  return rows
 def forecast(self,work):
  M=self.S.old;R={};N=E=A=0
  for a,f in enumerate(M.inc.ops):
   n=e=0
   for s in range(M.K):
    g=self.ids.get((a,s));k=len(self.dst[g])if g is not None else len(M.row(a,s))
    if g is not None or k>1:n+=1;e+=k
   R[a]=(n,e);work.charge(M.K,len(R),"spx_branch_shape")
  for d,(first,h) in self.effects.items():
   S=self.S.S[d];i=first if self.S.det else 0;A+=(len(S.actions)-i)*M.K
   for k in range(i,len(S.actions)-1):
    a=S.actions[k];n,e=R[a];N+=n;E+=e;work.charge(1,len(R),"spx_shape_forecast")
  # Named graph + two rolling state vectors + evaluation/posterior
  # scalar records. Logical entries, not Python allocated bytes.
  return Forecast(N,E,A,self.S.records+5*N+E+4*M.K+len(self.effects))
 def model(self,rows):
  rows=self.check(rows);M=self.S.old;D=dict(M.over)
  for k,A in zip(self.keys,rows):D[k]=A
  return Model(M.inc,((a,s,A)for (a,s),A in D.items()),M.layout.sizes)
 def code(self,rows):
  M=self.model(rows);return M.representation_menu()[0]

@dataclass(frozen=True)
class Eval:
 masses:tuple
 values:tuple
 choices:tuple
 lo:int
 hi:int

class Graph:
 """Positive child-first return DAG, common reference across all
 candidate shared rows. Supports multiple simultaneous row groups and
 any fixed Markov stochastic transitions outside them.
 """
 def __init__(self,domain,p,work,forecast=None):
  if p<2:raise ValueError("scaled mantissa")
  self.D=domain;self.S=domain.S;self.M=self.S.old;self.p=p;self.W=work;self.nodes=[];self.roots=[];self.edges=0
  F0=domain.forecast(work)if forecast is None else forecast;self.forecast=F0
  work.charge(0,F0.retained_records,"spx_graph_admission")
  for d,(first,h) in sorted(domain.effects.items()):
   A=self.S.tape.docs[d];O=self.S.S[d];K=self.M.K
   start=first if self.S.det else 0;state=O.states[first]if self.S.det else 0;begin=len(self.nodes)
   nxt=[-1]*K;tail=[I]*K
   for i in range(len(A)-1,start-1,-1):
    l,c=A[i];a=O.actions[i];z=self.S.tape.P[l,c]
    den=self.M.inc.rows[O.states[i]].prob(z,c)if self.S.det else z
    N=[];T=[]
    for s in range(K):
     g=domain.ids.get((a,s));r=positive(self.M.inc.rows[s].prob(z,c)/den,p);row=self.M.row(a,s)
     work.charge(1,F0.retained_records,"spx_graph_atom")
     if i+1==len(A):N.append(-1);T.append(r);continue # final transition sums1
     if g is None and len(row)==1:
      j=row[0][0];N.append(nxt[j]);T.append(mul(r,tail[j],p));continue
     E=[]
     if g is not None:
      for j in domain.dst[g]:E.append(Edge(j,nxt[j],mul(r,tail[j],p)))
     else:
      for j,q in primitive(row):E.append(Edge(j,nxt[j],mul(mul(r,tail[j],p),positive(q,p),p)))
     n=len(self.nodes);self.nodes.append(Node(-1 if g is None else g,tuple(E)));self.edges+=len(E);N.append(n);T.append(I)
     work.charge(len(E),F0.retained_records,"spx_graph_edge")
    nxt,tail=N,T
   self.roots.append(Root(d,begin,len(self.nodes),nxt[state],tail[state]))
  self.nodes=tuple(self.nodes);self.roots=tuple(self.roots)
  if len(self.nodes)!=F0.nodes or self.edges!=F0.edges:raise ArithmeticError("actual graph forecast")
  self.old_masses=(I,)*len(self.roots)if self.S.det else self._eval(self.D.old)[0]
 def _rates(self,rows):
  return tuple({j:positive(q,self.p)for j,q in primitive(A)}for A in self.D.check(rows))
 def _eval(self,rows=None,oracle=False,choices=None):
  if sum((rows is not None,oracle,choices is not None))!=1:raise ValueError("actual rows or source oracle")
  P=self._rates(rows)if rows is not None else None;p=self.p;V=[];C=[]
  for i,N in enumerate(self.nodes):
   R=Z;terms=[];best=None
   for e in N.edges:
    self.W.charge(1,self.forecast.retained_records,"spx_graph_eval")
    if N.group>=0 and P is not None:
     q=P[N.group].get(e.j)
     if q is None:continue
    elif N.group>=0 and choices is not None:
     if e.j!=choices[i]:continue
     q=I
    else:q=I
    a=mul(mul(e.weight,V[e.child]if e.child>=0 else I,p),q,p)
    if N.group>=0 and oracle:
     terms.append(a)
     if best is None or a.lo.cmp(best[0].lo)>0:best=(a,e.j)
    else:R=add(R,a,p)
   if N.group>=0 and oracle:
    if best is None:raise ArithmeticError("oracle domain")
    R=Interval(best[0].lo,maxlane(x.hi for x in terms));C.append(best[1])
   else:C.append(-1)
   if not R.lo.n:raise ArithmeticError("positive graph likelihood")
   V.append(R)
  masses=tuple(mul(r.weight,V[r.child]if r.child>=0 else I,p)for r in self.roots)
  return masses,tuple(V),tuple(C)
 def evaluate(self,rows=None,oracle=False,choices=None):
  m,V,C=self._eval(rows,oracle,choices);lo=hi=0
  for a,b in zip(m,self.old_masses):
   l,h=ratio_ticks(a,b,self.S.bits);lo+=l;hi+=h
  hi=min(hi,self.D.upper)
  if lo>hi:raise ArithmeticError("source upper inconsistency")
  return Eval(m,V,C,lo,hi)
 def oracle(self):
  U=self.evaluate(oracle=True)
  # Upper max may select a different continuation than the largest
  # lower endpoint. Re-evaluate the actually selected witness policy,
  # not the relaxed upper, before using posterior counts.
  W=self.evaluate(choices=U.choices)
  return U,W,self.posterior(W,choices=U.choices)
 def posterior(self,E,rows=None,choices=None):
  if (rows is None)==(choices is None):raise ValueError("one actual policy")
  P=self._rates(rows)if rows is not None else None;D=[defaultdict(lambda:Z)for k in self.D.keys];p=self.p
  for R in self.roots:
   if R.child<0:continue
   A={R.child:I};den=E.values[R.child]
   for i in range(R.end-1,R.begin-1,-1):
    u=A.pop(i,None)
    if u is None:continue
    N=self.nodes[i]
    for e in N.edges:
     self.W.charge(1,self.forecast.retained_records+len(A)+sum(map(len,D)),"spx_graph_posterior")
     if N.group<0:q=I
     elif P is not None:
      q=P[N.group].get(e.j)
      if q is None:continue
     else:
      if e.j!=choices[i]:continue
      q=I
     v=mul(mul(u,e.weight,p),q,p)
     if e.child>=0:A[e.child]=add(A.get(e.child,Z),v,p)
     if N.group>=0:
      g=mul(v,E.values[e.child]if e.child>=0 else I,p).div(den,p)
      D[N.group][e.j]=add(D[N.group][e.j],g,p)
  return tuple(dict(A)for A in D)


@dataclass(frozen=True)
class StreamOracle:
 upper:int
 witness_lo:int
 witness_hi:int
 counts:tuple
 chain_peak:int

def stream_oracle(D,p,work):
 """Exact directed max-relaxation/pure path witness with O(K) numeric
 rolling state and one chosen-decision record per offered opportunity,
 freed at each reset. Deterministic incumbent only. All complete
 candidate scores still use SPX exact/controlled Tape fallback.
 """
 S=D.S;M=S.old;K=M.K
 if not S.det:raise Refused("streaming oracle requires deterministic fixed transitions")
 U=lo=hi=0;C=[Counter()for k in D.keys];peak=0
 for d,(first,h) in sorted(D.effects.items()):
  A=S.tape.docs[d];O=S.S[d];B=[];V=[I]*K;W=[I]*K;link=[-1]*K
  for i in range(len(A)-1,first-1,-1):
   l,c=A[i];a=O.actions[i];z=S.tape.P[l,c];den=M.inc.rows[O.states[i]].prob(z,c);NV=[];NW=[];L=[]
   for s in range(K):
    r=positive(M.inc.rows[s].prob(z,c)/den,p);g=D.ids.get((a,s))
    work.charge(1,S.records+5*K+len(B),"spx_stream_atom")
    if i+1==len(A):NV.append(r);NW.append(r);L.append(-1);continue
    if g is None:
     j=M.row(a,s)[0][0];NV.append(mul(r,V[j],p));NW.append(mul(r,W[j],p));L.append(link[j]);continue
    H=[];best=None
    for j in D.dst[g]:
     v=mul(r,V[j],p);H.append(v);work.charge(1,S.records+6*K+len(B),"spx_stream_oracle_edge")
     if best is None or v.lo.cmp(best[0].lo)>0:best=(v,j)
    v,j=best;NV.append(Interval(v.lo,maxlane(x.hi for x in H)));NW.append(mul(r,W[j],p));L.append(len(B));B.append((g,j,link[j]))
    work.charge(0,S.records+5*K+len(B),"spx_stream_chain")
   V,W,link=NV,NW,L
  s=O.states[first];U+=ratio_ticks(V[s],I,S.bits)[1];a,b=ratio_ticks(W[s],I,S.bits);lo+=a;hi+=b
  t=link[s];peak=max(peak,len(B))
  while t>=0:
   g,j,t=B[t];C[g][j]+=1;work.charge(1,S.records+len(B)+sum(map(len,C)),"spx_stream_witness")
 # Exact integer used-path counts, not invented transition rates.
 return StreamOracle(min(U,D.upper),lo,min(hi,D.upper),tuple({j:Interval(Lane(n),Lane(n))for j,n in A.items()}for A in C),peak)

