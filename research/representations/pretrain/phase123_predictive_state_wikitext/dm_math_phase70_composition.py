"""Generic finite infix grammar and learned rational operators, source only.
Uses frozen Phase69 digit representation; no operator-name or precedence table.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product,permutations
from math import gcd,lcm
from time import perf_counter
from dataclasses import dataclass
import json
from dm_math_phase69_model import Model,contexts,key,unkey
from dm_math_phase69_schema import records
from dm_math_phase69_polynomial import Poly,read as pread,fw,powers,row
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from clutrr_phase68_compact import bankwire,bankread

@dataclass(frozen=True)
class Rational:
 numerator:Poly
 denominator:Poly
 def wire(self):return b'R'+field(self.numerator.wire())+field(self.denominator.wire())
 def predict(self,x,y):
  d=self.denominator.predict(x,y)
  return self.numerator.predict(x,y)/d if d else None

def fit_rat(R,degree):
 E=powers(degree);K=len(E);A={};n=0
 for x,y,z in R:
  X=row(x,y,E);q=list(X)+[-z*v for v in X];n+=1
  for i,r in sorted(A.items()):
   if q[i]:a=q[i];q=[v-a*w for v,w in zip(q,r)]
  if not any(q):continue
  i=next(i for i,v in enumerate(q)if v);a=q[i];q=[v/a for v in q]
  for j,r in list(A.items()):
   if r[i]:b=r[i];A[j]=[v-b*w for v,w in zip(r,q)]
  A[i]=q
  if len(A)==2*K:return None,{'rank':len(A),'status':'inconsistent','checked':n}
 if len(A)!=2*K-1:return None,{'rank':len(A),'status':'unidentified','checked':n}
 free=next(i for i in range(2*K)if i not in A);C=[-A[i][free]if i in A else F(1)for i in range(2*K)];
 # Primitive coefficients with last nonzero denominator term positive.
 b=lcm(*(v.denominator for v in C));Z=[int(v*b)for v in C];g=gcd(*Z);Z=[v//g for v in Z];S=next((v for v in Z[K:] if v),0)
 if not S:return None,{'rank':len(A),'status':'zero-denominator','checked':n}
 if S<0:Z=[-v for v in Z]
 P,Q=(Poly(tuple((a,b,F(c))for (a,b),c in zip(E,W)if c))for W in (Z[:K],Z[K:]));M=Rational(P,Q)
 if not all(M.predict(x,y)==z for x,y,z in R):return None,{'rank':len(A),'status':'undefined','checked':n}
 return M,{'rank':len(A),'status':'identified','checked':n,'degree':degree,'bytes':len(M.wire())}

def decodeop(z):
 if z[:1]!=b'R':return pread(z)
 a,p=readfield(z,1);b,p=readfield(z,p);assert p==len(z);return Rational(pread(a),pread(b))

def anum(M,w,sep):
 n=M.G.parse_num(w)
 if n is not None:return M.val(n)
 if sep is None or w.count(sep)!=1:return None
 a,b=w.split(sep);x=M.G.parse_num(a);y=M.G.parse_num(b)
 if x is None or y is None:return None
 y=M.val(y);return M.val(x)/y if y else None

def arender(M,x,sep):
 if x is None:return None
 if x.denominator==1:return M.render(x)
 a=M.render(F(x.numerator));b=M.render(F(x.denominator));return a+sep+b if a is not None and b is not None and sep is not None else None

def digit_runs(M,q):
 D=set(M.G.D);out=[];i=0
 while i<len(q):
  if q[i]not in D:i+=1;continue
  j=i+1
  while j<len(q)and q[j]in D:j+=1
  # Reuse frozen radix point; requires digit on both sides.
  if M.G.point is not None and j+1<len(q)and q[j]==M.G.point and q[j+1]in D:
   j+=2
   while j<len(q)and q[j]in D:j+=1
  out.append((i,j,M.val(M.G.parse_num(q[i:j]))));i=j
 return out

def inventory(M,R):
 ans=Counter(x for _,q,a in R for x in a if x not in M.G.D and x not in(M.G.sign,M.G.point));Q=[]
 # No supplied separator: all compatible single-byte answer punctuations.
 for v in [None]+[bytes([x])for x in sorted(ans)]:
  n=sum(anum(M,a,v)is not None for _,q,a in R);Q.append((n,v))
 Q.sort(key=lambda z:(-z[0],len(z[1]or b''),z[1]or b''));S=Q[0][1]
 B=Counter();direct=defaultdict(list);expr=[];bad=0
 for i,q,a in R:
  z=anum(M,a,S)
  if z is None:bad+=1;continue
  dr=digit_runs(M,q)
  if not dr:bad+=1;continue
  gaps=[q[v[1]:w[0]]for v,w in zip(dr,dr[1:])]
  if any(any(chr(x).isalpha()for x in g)for g in gaps):
   p=M.G.question(q)
   if p is None:bad+=1;continue
   k,x,y=p;direct[k].append((M.val(x),M.val(y),z));continue
  for g in gaps:B.update(x for x in g if not chr(x).isspace() and x not in M.G.D)
  expr.append((q,dr,z))
 return S,Q,B,direct,expr,bad

if __name__=='__main__':
 t=perf_counter();M=Model.read(Path('dm_math_phase69_selected.bin').read_bytes());R=list(records(Path('dm_math_phase70_fit.raw').read_bytes()));sep,Q,B,D,X,bad=inventory(M,R);print('inventory',len(R),sep,Q,B,'direct',list(map(len,D.values())),'expression',len(X),'bad',bad,flush=True)
 O={}
 for k,V in D.items():
  m,j=fit_rat(V,1);print('direct',len(V),j,'model',m.wire().hex()if m else None,flush=True)
  if m is not None:O[k]=m.wire()
 print('seconds',perf_counter()-t,'rational ops',len(set(O.values())),flush=True)
 Path('dm_math_phase70_rational_source.json').write_text(json.dumps(dict(scope='source-only rational answer separator and direct lexical operation fit',separator=sep.hex()if sep else None,records=len(R),expression_records=len(X),unparsed=bad,operator_symbols=dict(B),direct=[{'template':[w.hex()for w in k],'wire':v.hex(),'rows':len(D[k])}for k,v in O.items()],seconds=perf_counter()-t),indent=2))
