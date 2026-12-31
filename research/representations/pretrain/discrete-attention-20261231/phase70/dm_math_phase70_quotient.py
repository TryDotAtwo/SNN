"""Exact sufficient quotient of learned infix grammars via strict mixed
associativity on Q ∪ {undefined}. No test or source observations required.
Identities require both rational function and strict partial domain equality.
"""
from dm_math_phase70_model import Composition,syntaxwire
from dm_math_phase70_composition import Rational,Poly
from pathlib import Path
from time import perf_counter
import sympy as s,json
from itertools import product
X,Y,Z=s.symbols('x y z');V=(X,Y,Z)
def e(P,x,y):return s.Add(*(s.Rational(c.numerator,c.denominator)*x**a*y**b for a,b,c in P.terms))
def pq(o,x,y):
 if isinstance(o,Rational):return e(o.numerator,x,y),e(o.denominator,x,y)
 assert isinstance(o,Poly);return e(o,x,y),s.Integer(1)
def compose(f,g,left):
 # f is left operator, g right in raw x f y g z.
 if left:
  a,b=pq(f,X,Y)
  if b==0:return None,s.Poly(0,*V,domain=s.QQ)
  u,v=pq(g,a/b,Z)
 else:
  a,b=pq(g,Y,Z)
  if b==0:return None,s.Poly(0,*V,domain=s.QQ)
  u,v=pq(f,X,a/b)
 # Explicit strict domains; algebraic cancellation cannot erase b=0.
 Q=s.fraction(s.together(v))[0];D=s.Poly(s.expand(b*Q),*V,domain=s.QQ)
 if D.is_zero:return (None,D)
 return (s.cancel(u/v),D)
def radical(D):
 if D.is_zero:return None
 return D.sqf_part().monic().as_expr()
def pair(f,g):
 l,A=compose(f,g,True);r,B=compose(f,g,False)
 if A.is_zero or B.is_zero:return dict(neutral=A.is_zero and B.is_zero,reason='both undefined'if A.is_zero and B.is_zero else'one domain empty')
 delta=s.cancel(l-r);N=s.fraction(delta)[0];P=s.Poly(N,*V,domain=s.QQ);same_domain=radical(A)==radical(B)
 return dict(neutral=P.is_zero and same_domain,value_identity=P.is_zero,strict_domain_certificate=same_domain,left_domain=str(radical(A)),right_domain=str(radical(B)),delta=str(P.as_expr()),reason='strict identity'if P.is_zero and same_domain else'nonidentity'if not P.is_zero else'domain difference unresolved')
def reduction(spec,a,b):
 _,_,bs,r,assoc,_=spec;i=r[bs.index(a)];j=r[bs.index(b)];return i>j or (i==j and assoc[i]==0)
def compress(M):
 t=perf_counter();assert M.spec and all((o,c,b,ids)==(M.spec[0][0],M.spec[0][1],M.spec[0][2],M.spec[0][-1])for o,c,b,r,a,ids in M.spec)
 bs=M.spec[0][2];ids=M.spec[0][-1];OPS=dict(zip(bs,(M.op[i]for i in ids)));P={};K=[]
 for a,b in product(bs,repeat=2):
  if len({reduction(w,a,b)for w in M.spec})==1:continue
  z=pair(OPS[a],OPS[b]);P[str((a,b))]=z
  if not z['neutral']:K.append((a,b))
 G={}
 for w in M.spec:
  key=tuple(reduction(w,a,b)for a,b in K);u=syntaxwire(w);G.setdefault(key,[]).append(u)
 # All differences within each class are neutral under strict extension.
 R=tuple(sorted(min(v,key=lambda x:(len(x),x))for v in G.values()));N=Composition(M.base,M.numeric,M.sep,M.symbols,M.op_codes,M.wrappers,M.direct,R,M.gate);assert Composition.read(N.wire()).wire()==N.wire();J=dict(scope='sufficient exact strict rational behavioral quotient; unresolved domain differences kept separate',input=len(M.syntaxes),output=len(R),class_sizes=sorted(map(len,G.values())),compared=P,old_bytes=len(M.wire()),new_bytes=len(N.wire()),seconds=perf_counter()-t);return N,J
if __name__=='__main__':
 M=Composition.read(Path('dm_math_phase70_consensus.bin').read_bytes());N,J=compress(M);Path('dm_math_phase70_quotient.bin').write_bytes(N.wire());Path('dm_math_phase70_quotient.json').write_text(json.dumps(J,indent=2));print({k:v for k,v in J.items()if k!='compared'},flush=True)
