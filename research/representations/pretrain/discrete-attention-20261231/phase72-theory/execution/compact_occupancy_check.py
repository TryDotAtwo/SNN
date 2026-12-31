from compact_occupancy import *
from path_action_controller import Data,Model,actionwire
from itertools import product
from time import perf_counter
import json,resource,random,sys
t0=perf_counter();C=3
P=[(bytes([65+i]),)for i in range(9)]
B=(F(1,3),)*3
rows=[(B,0,[(F(1),P[0])],1),(B,1,[(F(2),P[1])],2),
      (B,2,[(F(1),P[0]),(F(2),P[2]),(F(4),P[3])],1),
      (B,0,[(F(1),P[2]),(F(2),P[3])],2), # same residual ratio
      (B,1,[(F(2),P[4]),(F(2),P[5])],1),
      (B,2,[(F(3,2),P[4]),(F(3,2),P[5])],1),
      (B,1,[(F(1),P[6]),(F(1,3),P[7]),(F(1,6),P[8])],1),(B,0,[],1)]
D=Data(rows,C);T=CompactOccupancy(D);by={};rev={};refwire={};bank=CompactBank(T)
for S in range(1<<len(D.paths)):
 k=T.key(S);v=D.occupancy(S);assert T.occupancy(k)==v
 assert k not in by or by[k]==v;assert v not in rev or rev[v]==k;by[k]=v;rev[v]=k
 assert tuple(T.iter_active(k))==tuple((i,e)for i,e in enumerate(v)if e)
 for e,m in T.groups(k,True):assert all(v[i]==e for i in inds(m))
 assert sum(m.bit_count()for e,m in T.groups(k,True))==len(v)
 assert tuple(T.factors(k,3,(2,1,1)))==tuple((1+e*F((2,1,1)[y]/b[y]-4,8),n)for (b,y,I,n),e in zip(D.obs,v))
 w=bytes([S%256])*2;bank.offer(S,w);refwire[k]=min(refwire.get(k,w),w)
# Strong exact collision canonical min wire.
assert bank.bank==refwire
# Moderate arbitrary sparse profile structural storage control.
r=random.Random(18);P=[(i.to_bytes(2,'little'),)for i in range(180)]
D=Data([(B,i%3,[(F(1),p)],1)for i,p in enumerate(P[:150])]+[(B,i%3,[(F(1),P[150+i]),(F(1+i%3),P[151+i])],1)for i in range(29)],3)
T=CompactOccupancy(D);Bnk=CompactBank(T);dense_bytes=0
for i in range(100):
 S=sum(1<<p for p in r.sample(range(len(D.paths)),i%30));k=T.key(S);assert T.occupancy(k)==D.occupancy(S)
 old=len(Bnk.bank);Bnk.offer_key(k,b'x')
 if len(Bnk.bank)>old:dense_bytes+=sys.getsizeof(D.occupancy(S))
print(json.dumps(dict(exhaustive=512,small_unique=len(by),large_named=T.named,compact=Bnk.stats(),dense_tuple_shallow_min_bytes=dense_bytes,seconds=perf_counter()-t0,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
