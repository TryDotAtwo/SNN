from attention_all_use_embedding import *
from equivariant_streaming_attention import LinearAttention
from certified_log_accumulation import exact
from random import Random
import json
U=((F(3,5),F(-4,5)),(F(4,5),F(3,5)));G=I(2);r=Random(55);n=5
Q=tuple(tuple(F(r.randrange(-4,5),10)for i in range(2))for j in range(n));K=tuple(tuple(F(r.randrange(-4,5),10)for i in range(2))for j in range(n))
docs=[tuple(r.randrange(n)for j in range(r.randrange(1,20)))for i in range(15)]
def base(di,t,y):return F(1,n)
menu=[(tuple(F(r.randrange(-5,6),10)for i in range(2)),tuple(F(r.randrange(-5,6),10)for i in range(2)))for j in range(12)]
z=2;lam=F(1,2);beta=F(2)
j,raw,s=score_menu(U,G,beta,lam,Q,K,z,docs,base,menu,1,1)
for (q,k),a in zip([(Q[z],K[z])]+menu,raw):
 QQ=Q[:z]+(q,)+Q[z+1:];KK=K[:z]+(k,)+K[z+1:];v=F(1)
 for di,doc in enumerate(docs):
  L=LinearAttention(U,G,beta,1,1,n)
  for t in range(len(doc)-1):
   y=doc[t+1];p=L.read(QQ[doc[t]])
   v*=base(di,t,y)if p is None else (1-lam)*base(di,t,y)+lam*p[y]
   L.append(KK[doc[t]],tuple(F(k==y)for k in range(n)))
 assert v==exact(a)
print(json.dumps(dict(controls=len(raw),chosen=j,stats=s,scope='arbitrary constructed raw sequences, no source-specific training claim')))
