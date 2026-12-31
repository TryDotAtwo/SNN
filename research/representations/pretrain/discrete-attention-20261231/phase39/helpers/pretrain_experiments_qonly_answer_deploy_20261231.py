"""Separate declared answer-class task, not ordinary raw language generation.
Proper positive canonical finite-decimal class prior, paid count/lexical
histogram background, Q-only point-mixture native programs/copy/literals.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from pathlib import Path
import struct,sys
from functools import lru_cache
ROOT=Path('/workspace/scratch/d8164a286e1c');sys.path.insert(0,str(ROOT))
from gsm_raw_arithmetic import LEX,OPS,apply,render
from gsm_question_route import FINAL
from qonly_base import uv,Cursor
from qonly_bank_deploy import descriptor,pread,fwire,fread,features,parse

@lru_cache(maxsize=None)
def universe(y):
 """Proper law on '?' or canonical signed nonzero/zero finite decimals.
 Equal prior on four disjoint grammar categories, exact geometric lengths.
 """
 if y in (b'?',b'0'):return F(1,4)
 neg=y.startswith(b'-');w=y[1:]if neg else y
 if not w:return F(0)
 z=w.split(b'.')
 if len(z)>2 or not z[0]or any(x not in b'0123456789'for x in z[0]):return F(0)
 a=z[0];b=z[1]if len(z)==2 else b''
 if len(z)==2 and(not b or b[-1]==48 or any(x not in b'0123456789'for x in b)):return F(0)
 if a==b'0':
  if not b:return F(0)
  # nonzero purely fractional, sign, positive fraction length.
  return F(1,8*(1<<len(b))*9*(10**(len(b)-1)))
 if a[0]==48:return F(0)
 # nonzero integer part, sign, positive integer length, then optional frac.
 p=F(1,8*(1<<len(a))*9*(10**(len(a)-1))*(1<<(len(b)+1)))
 if b:p/=9*(10**(len(b)-1))
 return p
def target(a):
 m=FINAL.search(a)
 if m is None:return b'?'
 try:z=F(m.group().strip().replace(b',',b'').decode());s=render(z)
 except ValueError:return b'?'
 return s if s is not None else b'?'
def field(x):x=bytes(x);return uv(len(x))+x
def rowwire(D):
 assert D and all(n>0 and universe(y)>0 for y,n in D.items())
 return uv(len(D))+b''.join(field(y)+uv(n)for y,n in sorted(D.items()))
def rowread(r):
 D={}
 for _ in range(r.u()):
  y=r.take(r.u());n=r.u();assert n>0 and y not in D and universe(y)>0;D[y]=n
 assert D;return D
class Hist:
 def __init__(self,D):
  self.D=dict(D);self.N=sum(D.values());self.T=len(D);self.den=self.N+self.T;assert self.N>0
 def p(self,y,back):return (self.D.get(y,0)+self.T*back)/self.den
 def components(self):
  return F(self.T,self.den),{y:F(n,self.den)for y,n in self.D.items()}
class ClassBase:
 def __init__(self,root,counts=None,lex=None):
  self.root=Hist(root);self.count={int(n):Hist(D)for n,D in (counts or {}).items()};self.lex={f:Hist(D)for f,D in (lex or {}).items()};self.count_cache={};self.mode_cache={}
 def p0(self,y):return self.root.p(y,universe(y))
 def pn(self,n,y):
  p=self.p0(y);r=self.count.get(n);return r.p(y,p)if r else p
 def prob(self,n,F0,y):
  p=self.pn(n,y);R=[self.lex[f]for f in F0 if f in self.lex]
  return (p+sum((r.p(y,p)for r in R),F(0)))/(1+len(R))
 def count_components(self,n):
  if n not in self.count_cache:
   a,P=self.root.components();D=dict(P);R=self.count.get(n)
   if R:
    b,Q=R.components();a*=b;D={y:p*b for y,p in D.items()}
    for y,p in Q.items():D[y]=D.get(y,F(0))+p
   assert a+sum(D.values(),F(0))==1;self.count_cache[n]=(a,D)
  return self.count_cache[n]
 def components(self,n,F0):
  a,P=self.count_components(n);R=[self.lex[f]for f in F0 if f in self.lex];b=F(1);D=defaultdict(F)
  for r in R:
   c,Q=r.components();b+=c
   for y,p in Q.items():D[y]+=p
  k=1+len(R);b/=k;a*=b
  D={y:p/k for y,p in D.items()}
  for y,p in P.items():D[y]=D.get(y,F(0))+p*b
  assert a+sum(D.values(),F(0))==1
  return a,D
 def pack(self):
  b=bytearray(b'QAB1'+rowwire(self.root.D)+uv(len(self.count)))
  for n,r in sorted(self.count.items()):b+=uv(n)+rowwire(r.D)
  b+=uv(len(self.lex))
  for f,r in sorted(self.lex.items()):b+=fwire(f)+rowwire(r.D)
  return bytes(b)
 @classmethod
 def unpack(cls,b):
  r=Cursor(b);assert r.take(4)==b'QAB1';D=rowread(r);C={};L={}
  for _ in range(r.u()):
   n=r.u();assert n not in C;C[n]=rowread(r)
  for _ in range(r.u()):
   f=fread(r);assert f and f not in L;L[f]=rowread(r)
  assert r.i==len(b);M=cls(D,C,L);assert M.pack()==b;return M

def unique_values(L):return tuple(dict.fromkeys(v for v,s in L))
def root_eval(t,L,memo):
 if t in memo:return memo[t]
 if t[0]=='L':v=L[t[1]][0]if t[1]<len(L)else None
 else:
  _,o,a,b=t;x=root_eval(a,L,memo);y=root_eval(b,L,memo);v=apply(OPS[o],x,y)if x is not None and y is not None else None
 memo[t]=v;return v
def output(p,L,Q,memo):
 if p[0]=='P':
  v=root_eval(p[1],L,memo);s=render(v)if v is not None else None
 elif p[0]=='Q':
  assert len(p[1])==1;i=p[1][0];s=render(Q[i])if i<len(Q)else None
 else:assert p[0]=='L' and len(p[1])==1;s=p[1][0]
 return s if s is not None and universe(s)>0 else None
def module(rows):
 assert all(1<=t<=255 for _,_,t in rows)
 return b'QAS2'+uv(len(rows))+b''.join(descriptor(p)+fwire(f)+bytes([t])for p,f,t in rows)
def unpack_module(b):
 r=Cursor(b);assert r.take(4)==b'QAS2';D=[]
 for _ in range(r.u()):
  p=pread(r);f=fread(r);t=r.take(1)[0];assert t>0
  if p[0]!='P':assert len(p[1])==1
  D.append((p,f,t))
 assert r.i==len(b) and module(D)==b
 return D
def pack(B,rows):
 a=B.pack();b=module(rows);return b'QAM1'+struct.pack('<II',len(a),len(b))+a+b
def unpack(raw):
 assert raw[:4]==b'QAM1';a,b=struct.unpack_from('<II',raw,4);assert len(raw)==12+a+b
 return ClassBase.unpack(raw[12:12+a]),unpack_module(raw[12+a:])
def prior(q,rows):
 L=parse(q);Q=unique_values(L);F0=features(q);memo={};boost=defaultdict(F);beta=F(1);native=set()
 for p,f,t in rows:
  s=output(p,L,Q,memo)if not f or f in F0 else None
  if s is not None:
   g=F(t,256);beta*=1-g
   boost={y:a*(1-g)for y,a in boost.items()}
   boost[s]=boost.get(s,F(0))+g
   if p[0]=='P':native.add(s)
 assert beta+sum(boost.values(),F(0))==1
 return len(L),F0,Q,beta,dict(boost),native
def distribution(B,rows,q):
 n,F0,Q,beta,boost,native=prior(q,rows);a,D=B.components(n,F0);D={y:beta*p for y,p in D.items()}
 for y,p in boost.items():D[y]=D.get(y,F(0))+p
 a*=beta;assert a+sum(D.values(),F(0))==1
 return a,D,native,Q
def probability(B,rows,q,y):
 n,F0,Q,beta,boost,native=prior(q,rows);return beta*B.prob(n,F0,y)+boost.get(y,F(0))
def predict(B,rows,q):
 a,D,native,Q=distribution(B,rows,q)
 # All unseen empirical/boost classes have only scaled universe law, whose
 # tie-smallest maximum is '0'; '?' included for explicit tie clarity.
 K=set(D)|{b'0',b'?'}
 w=min(K,key=lambda y:(-(D.get(y,F(0))+a*universe(y)),y))
 return w,w in native,w not in {render(v)for v in Q}
def selftest():
 D=[(b'1 plus 2',b'3'),(b'2 plus 3',b'5'),(b'1 minus 1',b'0')]
 B=ClassBase(Counter(y for _,y in D),{2:Counter(y for _,y in D)},{(b'plus',):{b'3':1,b'5':1}})
 P=('P',('O',0,('L',0),('L',1)));R=[(P,(),128),(('L',(b'0',)),(b'minus',),5)]
 C,T=unpack(pack(B,R));assert T==R
 for q,y in D:
  a,F0,n,Q=distribution(C,T,q);assert a+sum(F0.values(),F(0))==1
  for z in (b'?',b'0',b'3',b'5',b'999',b'-0.1'):
   assert probability(C,T,q,z)==F0.get(z,F(0))+a*universe(z)
  z,_,_=predict(C,T,q);assert all(probability(C,T,q,z)>=probability(C,T,q,v)for v in set(F0)|{b'?',b'0'})
 assert universe(b'0')==universe(b'?')==F(1,4)and universe(b'-0')==universe(b'01')==universe(b'1.0')==0
 return {'proper_and_wire':3,'class_prob_controls':18}
if __name__=='__main__':print(selftest())
