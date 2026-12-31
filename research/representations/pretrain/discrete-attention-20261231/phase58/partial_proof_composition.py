"""Proper normalized partial proof grammar from learned opaque binary rules.
No hidden ontology or proof paths. Absent cells kill derivation rather than
inject a base row into an intermediate semantic operation. Final explicit
base reserve/fallback. Source-only, not used to re-evaluate spent panels.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from binary_composition_learning import Model,decode,uv,readuv,layer_dag,normalize,ratio_bag,bag_cmp,interval
from integer_composition_chart import IntegerRules
from time import perf_counter

def proof_mass(M,e,s,t):
 I=IntegerRules(M);C=I.C;L,E,V=layer_dag(e,s,t)
 if L is None or L==0:return tuple(0 for _ in M.base),dict(depth=L,work=0)
 # Uniform Q-scaled leaves: OOV uses positive base, an explicit law.
 D=defaultdict(lambda:[0]*C);work=0;W=defaultdict(int)
 for u,v,l in E:
  z=D[u,v];W[u,v]+=1
  if 0<=l<C:z[l]+=I.Q
  else:
   for c,h in enumerate(I.B):z[c]+=h*I.G
 rows=[(a,b,tuple(int(q*I.Q)for q in M.rowlaw(r)))for (a,b),r in M.rows.items()]
 for k in range(2,L+1):
  for i in range(L-k+1):
   j=i+k
   for m in range(i+1,j):
    for u in V[i]:
     for v in V[j]:
      for w in V[m]:
       A=D.get((u,w));B=D.get((w,v))
       if A is None or B is None:continue
       z=D[u,v];W[u,v]+=W[u,w]*W[w,v]
       for a,b,R in rows:
        h=A[a]*B[b]
        if h:
         for c,x in enumerate(R):z[c]+=h*x
       work+=C*len(rows)
   for i in range(L-k+1):
    for u in V[i]:
     for v in V[i+k]:
      if (u,v)in D:assert sum(D[u,v])<=W[u,v]*I.Q**(2*k-1)
 return tuple(D[s,t]),dict(depth=L,work=work,structural_mass=W[s,t],denominator=I.Q**(2*L-1))
class ProofModel:
 def __init__(self,M,k,j):
  if k<0 or not 0<=j<1<<k:raise ValueError('positive base reserve gate')
  while j and not j&1:j//=2;k-=1
  self.M=M;self.k=k if j else 0;self.j=j;self.g=F(j,1<<self.k)
 def wire(self):
  if not self.j:return Model(self.M.symbols,self.M.base,{}).wire()
  return b'BCP1'+uv(self.k)+self.j.to_bytes((self.k+7)//8,'little')+self.M.wire()
 @classmethod
 def read(cls,w):
  if w[:4]==b'BCA2':
   M=decode(w)
   if M.rows:raise ValueError('OFF must have no active rules')
   return cls(M,0,0)
  if w[:4]!=b'BCP1':raise ValueError('magic')
  k,i=readuv(w,4);n=(k+7)//8;j=int.from_bytes(w[i:i+n],'little');M=decode(w[i+n:]);z=cls(M,k,j)
  if z.wire()!=w:raise ValueError('canonical')
  return z
 def predict(self,e,s,t):
  if not self.j:return self.M.base,dict(route='OFF')
  S,z=proof_mass(self.M,e,s,t);Z=sum(S)
  if not Z:return self.M.base,dict(route='no successful proof',**z)
  q=normalize(S);p=tuple((1-self.g)*b+self.g*x for b,x in zip(self.M.base,q));assert sum(p)==1 and min(p)>0
  return p,dict(route='partial proof conditioned',successful_mass=F(Z,z['structural_mass']*z['denominator']),**z)

def fit_reserve(M,docs,max_k,seconds=None):
 """Exact finite gate fit given actual partial rule bank; no row claim.
 Positive base+conditional proof target likelihood affine in global gate.
 Actual full model code fee, includes complete rule bank cost vs OFF.
 """
 start=perf_counter();end=float('inf')if seconds is None else start+seconds;P=[];old=[]
 for e,s,t,y in docs:
  if perf_counter()>=end:return ProofModel(M,0,0),dict(status='unresolved proof prep')
  S,z=proof_mass(M,e,s,t);b=M.base[y];q=F(S[y],sum(S))if sum(S)else b;old.append(b);P.append((b,q-b))
 if not old:raise ValueError('docs')
 base=ProofModel(M,0,0);best=();X=base;checked=0
 # Fixed width positive dyadic gate grids; exact adjacent probability
 # product sign from log-concavity, canonical reduction of even tickets.
 for k in range(1,max_k+1):
  D=1<<k;lo=1;hi=D-1
  while lo<hi:
   if perf_counter()>=end:break
   m=(lo+hi)//2;a=[p+q*F(m+1,D)for p,q in P];b=[p+q*F(m,D)for p,q in P];z=ratio_bag(a,b,0)
   if bag_cmp(z)>0:lo=m+1
   else:hi=m
  if perf_counter()>=end:break
  for j in {lo,hi}:
   V=ProofModel(M,k,j);g=V.g;new=[p+q*g for p,q in P];z=ratio_bag(new,old,len(V.wire())-len(base.wire()));checked+=1
   if bag_cmp(z,best)>0:best=z;X=V
 X=ProofModel.read(X.wire());return X,dict(status='complete fixed rule bank gate'if perf_counter()<end else'unresolved budget',model_bytes=len(X.wire()),paid_gain_bits=interval(best),checked=checked,seconds=perf_counter()-start)

def control():
 S=(b'a',b'b',b'c');M=Model(S,normalize((1,1,1)),{(0,1):(0,3,(2,7)),(2,0):(0,3,(1,7))});E=((0,1,0),(1,2,1),(2,3,0));P=ProofModel(M,2,3);x,z=P.predict(E,0,3);assert z['route']=='partial proof conditioned' and sum(x)==1
 E2=((0,1,1),(1,2,1));p,z=P.predict(E2,0,2);assert p==M.base and z['route']=='no successful proof'
 docs=[(E,0,3,1)]*80;Q,z=fit_reserve(M,docs,4);assert ProofModel.read(Q.wire()).predict(E,0,3)[0]==Q.predict(E,0,3)[0]
 print(dict(status='PASS',conditional_probability=[str(q)for q in x],fit=z,scope='constructed only, no prior heldout retest'))
if __name__=='__main__':control()
