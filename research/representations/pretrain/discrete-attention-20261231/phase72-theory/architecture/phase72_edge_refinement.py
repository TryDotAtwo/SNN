"""General neutral source/semantic refinement. Observed-source
factorization P_u(x) r(t|x) C_t(v) proper, no raw source distortion.
Finite terminal observer actual wire; latent-first conditional source
available only with actual terminal mass computation."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from dataclasses import dataclass
from time import perf_counter
from phase72_common import Meter,Refused,put,get,field,readfield
from phase72_common import norm,row_wire,row_read,row_terms,ExactCompare
from phase72_common import pack_ids,unpack_ids
from phase72_grounding_source import fit_row
from phase72_grounding_transport import Grounding,Transport,rational_row
from phase72_circuit import compare_cancel
from phase72_edge_grounding import Model

class Observer:
 """Portable finite raw byte DFA and proper stochastic terminal type
 rows. Arbitrary learned topology/output bank, no semantic words."""
 def __init__(self,trans,rows):
  self.trans=tuple(tuple(r)for r in trans);self.rows=tuple(tuple(r)for r in rows);S=len(self.trans)
  if S<1 or len(self.rows)!=S or any(len(r)!=256 or any(not isinstance(x,int)or not 0<=x<S for x in r)for r in self.trans)or any(len(r)!=len(self.rows[0])or not r or min(r)<0 or not any(r)or any(not isinstance(x,int)for x in r)for r in self.rows):raise ValueError('observer')
  self.S=S;self.T=len(self.rows[0]);self.P=tuple(norm(r)for r in self.rows)
 def run(self,w,s=0):
  for c in w:s=self.trans[s][c]
  return s
 def law(self,w):return self.P[self.run(w)]
 def wire(self):
  z=b'FTO1'+put(self.S)+put(self.T)
  for r in self.trans:
   A=[b'\0'+pack_ids(r,self.S)]
   for d in set(r):
    E=tuple((i,x)for i,x in enumerate(r)if x!=d);A.append(b'\1'+put(d)+put(len(E))+b''.join(bytes([i])+put(x)for i,x in E))
   z+=min(A,key=lambda x:(len(x),x))
  return z+b''.join(row_wire(r)for r in self.rows)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'FTO1';S,p=get(z,4);T,p=get(z,p);D=[];R=[]
  for _ in range(S):
   k=z[p];p+=1
   if k==0:r,p=unpack_ids(z,p,256,S)
   else:
    assert k==1;d,p=get(z,p);n,p=get(z,p);r=[d]*256;last=-1
    for _ in range(n):
     i=z[p];p+=1;x,p=get(z,p);assert i>last and x!=d;last=i;r[i]=x
   D.append(tuple(r))
  for _ in range(S):r,p=row_read(z,p,T);R.append(r)
  M=cls(D,R);assert p==len(z)and M.wire()==z;return M
 def fit(self,C,cmp,meter,deadline):
  return Observer(self.trans,tuple(fit_row(r,(C[s,t]for t in range(self.T)),cmp,meter,deadline)for s,r in enumerate(self.rows)))

def neutral(c,O,T):
 c=tuple(map(F,c));return T.U==O.T and T.V==len(c)and all(T.marginal(r)==c for r in O.P)

def rank(A):
 P={}
 for a in A:
  a=list(map(F,a))
  for i,r in sorted(P.items()):
   if a[i]:
    x=a[i];a=[u-x*v for u,v in zip(a,r)]
  i=next((j for j,x in enumerate(a)if x),None)
  if i is not None:P[i]=tuple(x/a[i]for x in a)
 return len(P)

def contrast_ranks(c,O,T):
 """Pointwise neutrality r_s C'=c ⇒ columns C'−1 c in null span
 of all r_s; rank(source row differences)+rank(semantic contrasts)
 ≤ T−1. Includes arbitrary finite observer menu, not only binary."""
 if not neutral(c,O,T):raise ValueError('not neutral')
 x=rank(tuple(tuple(a-b for a,b in zip(r,O.P[0]))for r in O.P));y=rank(tuple(tuple(a-b for a,b in zip(r,c))for r in T.P));assert x+y<=O.T-1
 return x,y,O.T-1

def rank1_neutral(trans,contrast,c,i,j):
 """Minimal three-child simultaneous rank1 source and semantic
 variation. Contrast supplied by observable finite source states,
 not target labels. Max simplex-safe rational amplitudes."""
 c=tuple(map(F,c));f=tuple(map(F,contrast));assert i!=j and min(c)>=0 and sum(c)==1 and c[i]>0 and c[j]>0 and all(-1<=x<=1 for x in f)
 O=Observer(trans,tuple(rational_row((F(1+x,3),F(1-x,3),F(1,3)))for x in f))
 d=min(c[j],c[i]/2);g=tuple(d if v==i else-d if v==j else F(0)for v in range(len(c)))
 a=tuple(x+y for x,y in zip(c,g));b=tuple(x-2*y for x,y in zip(c,g));T=Transport((rational_row(a),rational_row(a),rational_row(b)))
 assert neutral(c,O,T);return O,T

class RefinedGrounding:
 """OFR1 source fixed original GOP1. Per original lexical type,
 observable conditional sub-type observer and new CPT. Source marginal
 unchanged for ANY proper observer/CPT (not just neutral seed).
 Old CPT row for refined type kept as paid original/reference ABI."""
 def __init__(self,base,refinements):
  self.base=base;self.refinements=dict(refinements);self.T=base.T;self.pi=base.pi;self.g=base.g;self.source=base.source;self.prior=base.prior;self.modes=base.modes
  if any(not 0<=u<base.T.U or O.T!=T.U or T.V!=base.T.V for u,(O,T)in self.refinements.items()):raise ValueError('refined dimensions')
 def q_evidence(self,*a,**k):return self.base.q_evidence(*a,**k)
 def semantic(self,alpha,w):
  R=[F(0)]*self.T.V
  for u,a in enumerate(alpha):
   if u in self.refinements:
    O,T=self.refinements[u];p=T.marginal(O.law(w))
   else:p=self.T.P[u]
   for v,x in enumerate(p):R[v]+=a*x
  assert sum(R)==1;return tuple(R)
 def is_neutral(self):
  return all(neutral(self.T.P[u],O,T)for u,(O,T)in self.refinements.items())
 def wire(self):
  return b'OFR1'+field(self.base.wire())+put(len(self.refinements))+b''.join(put(u)+field(O.wire())+field(T.wire())for u,(O,T)in sorted(self.refinements.items()))
 @classmethod
 def read(cls,z):
  assert z[:4]==b'OFR1';w,p=readfield(z,4);B=Grounding.read(w);n,p=get(z,p);A={}
  for _ in range(n):
   u,p=get(z,p);w,p=readfield(z,p);O=Observer.read(w);w,p=readfield(z,p);T=Transport.read(w);assert u not in A;A[u]=(O,T)
  M=cls(B,A);assert p==len(z)and M.wire()==z;return M

@dataclass
class Credit:
 base:Counter
 observer:dict
 cpt:dict

def collect(G,E):
 """Actual semantic edge adjoints from existing provider. Source
 posterior alpha fixed; subtype draws conditional observed descriptor,
 no raw denominator change. Independent use vs persistent birth as
 provided by actual adjoint ABI."""
 B=Counter();A=defaultdict(Counter);C=defaultdict(Counter)
 for k,D in E.gradients.items():
  v=E.descriptors[k]
  for u,a in enumerate(v.alpha):
   if u not in G.refinements:
    for j,x in enumerate(D):B[u,j]+=a*G.T.P[u][j]*x
   else:
    O,T=G.refinements[u];s=O.run(v.desc.word)
    for t,p in enumerate(O.P[s]):
     for j,x in enumerate(D):
      q=a*p*T.P[t][j]*x;A[u][s,t]+=q;C[u][t,j]+=q
 return Credit(B,A,C)

def terms(G,C):
 R=list(G.T.qterms(C.base))
 for u,(O,T)in G.refinements.items():
  R.extend((O.P[s][t],n)for(s,t),n in C.observer[u].items()if n)
  R.extend(T.qterms(C.cpt[u]))
 return tuple(R)

def fit(M,C,cmp=None,meter=None,deadline=float('inf')):
 """Fixed source/pi and proper observer/CPT rows. Expected complete
 Q conditional lower exact, source marginal unchanged. Actual full
 code, retain if paid negative. No source lexical likelihood credit."""
 G=M.ground;cmp=cmp if cmp is not None else ExactCompare();T=G.T.fit(C.base,cmp,meter,deadline);R={}
 # Refined base rows never consumed, retain original actual values.
 rows=tuple(G.T.rows[u]if u in G.refinements else T.rows[u]for u in range(G.T.U));B=Grounding(G.prior,Transport(rows),G.modes,G.source)
 for u,(O,T)in G.refinements.items():
  R[u]=(O.fit(C.observer[u],cmp,meter,deadline),T.fit(C.cpt[u],cmp,meter,deadline))
 X=Model(RefinedGrounding(B,R),M.core);p=terms(G,C);q=terms(X.ground,C)
 if compare_cancel(cmp,q,len(X.wire()),p,len(M.wire()))>0:return X,q,p
 return M,p,p

def events(B,h):
 """Actual one boundary event list of proper GapBank, literal vs
 native separate even same raw word."""
 s=B.s;g=F(0)if B.lex is None else norm(B.gate.base[h])[1];R=[]
 for c,p in zip(B.alphabet,B.B):
  z=(1-s)*(1-g)*p
  if z:R.append((bytes([c]),z))
 if B.lex is not None:
  for w,p in zip(B.lex.atoms,B.lex.P[h]):
   z=(1-s)*g*p
   if z:R.append((w,z))
 assert sum(p for w,p in R)+s==1;return tuple(R)

def terminal_gap(B,h,O,meter=None,deadline=float('inf')):
 """Exact terminal subtype mass for actual proper stopped gap source.
 Event-boundary observer state chain Q; (I−Q) H = s R. Row sums
 1−s<1 ⇒ invertible, finite proper source, rational exact.
 Named dense prep and arithmetic cells, not total BigInt/RSS."""
 m=meter if meter is not None else Meter();S=O.S;T=O.T;E=events(B,h);A=[]
 for s in range(S):
  Q=[F(0)]*S
  for w,p in E:
   if perf_counter()>=deadline:raise Refused('deadline')
   m.add('terminal_event_bytes',len(w));Q[O.run(w,s)]+=p
  A.append([F(s==t)-q for t,q in enumerate(Q)]+[B.s*x for x in O.P[s]])
 for j in range(S):
  if perf_counter()>=deadline:raise Refused('deadline')
  i=next(i for i in range(j,S)if A[i][j]);A[i],A[j]=A[j],A[i];v=A[j][j];A[j]=[x/v for x in A[j]]
  for i in range(S):
   if i!=j and A[i][j]:
    v=A[i][j];m.add('terminal_elimination_cells',S+T);A[i]=[x-v*y for x,y in zip(A[i],A[j])]
 H=tuple(tuple(r[S:])for r in A);assert all(min(r)>=0 and sum(r)==1 for r in H);return H

def conditioned_row(B,h,O,H,s,t):
 """Latent-first source given terminal subtype t with positive H.
 Doob conditional STOP/event weights exact; eventual STOP inherited
 by conditioning original proper stopped process."""
 z=H[s][t]
 if not z:raise ValueError('unavailable subtype')
 stop=B.s*O.P[s][t]/z;R=tuple((w,p*H[O.run(w,s)][t]/z)for w,p in events(B,h)if H[O.run(w,s)][t])
 assert stop+sum(p for w,p in R)==1
 return stop,R

def latent_first_prior(pi,mode,typed_terminal,base_terminal):
 """Actual original per-type mixed raw source terminal expectation.
 Caller supplies exact common-base terminal probabilities; if no such
 computation, use observed-source factorization rather than pretend."""
 g=F(mode);pi=tuple(map(F,pi));assert 0<=g<=1 and min(pi)>=0 and sum(pi)==1 and len(pi)==len(typed_terminal)==len(base_terminal)
 A=[]
 for h,p in enumerate(pi):
  x,y=base_terminal[h],typed_terminal[h];assert len(x)==len(y)and min(x)>=0 and min(y)>=0 and sum(x)==sum(y)==1
  R=tuple((1-g)*a+g*b for a,b in zip(x,y));assert sum(R)==1 and min(R)>=0
  A.append(tuple(F(p)*x for x in R))
 return tuple(A)
