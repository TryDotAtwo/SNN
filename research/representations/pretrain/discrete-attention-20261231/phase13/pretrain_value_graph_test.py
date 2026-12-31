"""Controls historical triples/typed addresses directly by literal scans of every earlier record including collisions; checks exact legal observed string chronology independently of the index."""
import random
from pretrain_value_graph import Graph,History,Types
def test():
 rng=random.Random(28);T=Types([(b"u",),(b"v",)]);n=0
 for _ in range(24):
  g=Graph(T);records=[]
  for i in range(18):
   r=tuple(bytes([48+rng.randrange(6)]) for j in range(3));typ=rng.choice((b"u",b"v",b"other"));g.insert(r,typ,i);records.append((r,T(typ),i))
   a=tuple(bytes([48+rng.randrange(7)]) for j in range(2));P=dict((k,(w,j)) for k,w,j in g.offers(a))
   for tag in range(4):
    for src in range(3):
     for ix,dst in enumerate(x for x in range(3) if x!=src):
      for u in range(2):
       k=(tag*6+2*src+ix)*2+u
       expected=next(((r[dst],t) for r,tt,t in reversed(records) if (tag==0 or tag==tt) and r[src]==a[u]),(b'',-1))
       assert g.lookup(a,k)==P.get(k,(b'',-1))==expected;n+=1
 return n
