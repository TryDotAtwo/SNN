"""Exact common integer-scaled proper binary composition chart.
Source-only; does not access any frozen prior data. No gcd per event.
"""
from fractions import Fraction as F
from math import lcm,comb
from collections import defaultdict
from binary_composition_learning import layer_dag,normalize,Model,reduced,predict
class IntegerRules:
 def __init__(self,M):
  self.M=M;self.C=len(M.symbols);B=reduced(M.base);self.d=sum(B);self.B=B;self.G=1<<max((r[1]for r in M.rows.values()),default=0);self.Q=self.d*self.G
  self.spike=[];self.dense=[]
  for (a,b),(mode,k,t)in M.rows.items():
   g=self.G>>k
   if mode==0:self.spike.append((a,b,t[0],t[1]*g))
   else:self.dense.append((a,b,tuple(x*g*self.d for x in t)))
 def add_product(self,Z,A,B):
  # Nonnegative factored raw output: default mass in G units, actual
  # compact spike contributes one output; dense row contributes Q units.
  mass=self.G*sum(A)*sum(B)
  for a,b,y,g in self.spike:
   q=A[a]*B[b]*g;mass-=q;Z[y]+=q*self.d
  for a,b,T in self.dense:
   q=A[a]*B[b];mass-=q*self.G
   if q:
    for y,v in enumerate(T):Z[y]+=q*v
  assert mass>=0
  for y,v in enumerate(self.B):Z[y]+=mass*v
 def law(self,e,s,t,work_cap=None):
  L,E,V=layer_dag(e,s,t);C=self.C
  if L is None or L==0:return self.M.base,dict(depth=L,route='base',work=0)
  oov=any(not 0<=a<C for u,v,a in E);leaf_scale=self.Q if oov else 1;D=defaultdict(lambda:[0]*C);W=defaultdict(int);work=0;bits=0
  for u,v,a in E:
   z=D[u,v];W[u,v]+=1
   if 0<=a<C:z[a]+=leaf_scale
   else:
    for y,b in enumerate(self.B):z[y]+=b*self.G
  # Whole raw count path mass times Catalan bracket count is tracked
  # independently and proves required integer width, no guessed precision.
  for k in range(2,L+1):
   for i in range(L-k+1):
    j=i+k
    for q in range(i+1,j):
     for u in V[i]:
      for v in V[j]:
       for w in V[q]:
        A=D.get((u,w));B=D.get((w,v))
        if A is None or B is None:continue
        cost=C+len(self.spike)+C*len(self.dense)
        if work_cap is not None and work+cost>work_cap:return self.M.base,dict(depth=L,route='resource fallback',work=work)
        self.add_product(D[u,v],A,B);W[u,v]+=W[u,w]*W[w,v];work+=cost
   exponent=2*k-1 if oov else k-1
   for i in range(L-k+1):
    for u in V[i]:
     for v in V[i+k]:
      if (u,v) in D:
       expected=W[u,v]*self.Q**exponent;assert sum(D[u,v])==expected;bits=max(bits,expected.bit_length())
  X=D[s,t];bits=max(bits,sum(X).bit_length());return normalize(X),dict(depth=L,route='exact integer chart',work=work,max_integer_bits=bits,common_denominator=self.Q,oov_leaf_scale=oov,word64_admitted=bits<=64)

def control():
 from random import Random
 r=Random(6);C=4;S=tuple(bytes([x])for x in range(C));B=normalize((1,2,4,7));R={(0,1):(0,3,(3,5)),(2,3):(1,3,(1,2,2,3)),(3,0):(0,2,(1,3))};M=Model(S,B,R);Q=IntegerRules(M);checks=0;bits=0
 for n in range(2,8):
  for n0 in range(12):
   e=[]
   for j in range(n-1):
    e.append((j,j+1,r.randrange(-1,C)))
    for k in range(j+2,n):
     if r.randrange(3)==0:e.append((j,k,r.randrange(-1,C)))
   a,x=Q.law(e,0,n-1);b,y=predict(M,e,0,n-1);assert a==b;checks+=1;bits=max(bits,x.get('max_integer_bits',0))
 print(dict(status='PASS',exact_graph_controls=checks,max_integer_bits=bits,scope='constructed source-only, no prior test rerun'))
if __name__=='__main__':control()
