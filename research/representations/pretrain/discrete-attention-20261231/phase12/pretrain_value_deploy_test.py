import math,random
from pretrain_value_rows import WB,extract
from pretrain_value_run_law import DIG,logratio
from pretrain_value_selector import parse,choice
from pretrain_value_deploy import Memory
class P:
 # Deterministic test fixture; public simulator sees observed prefix only.
 def __init__(self):self.v=b'';self.prev=False
 def feed(self,x):
  if x in DIG:self.v+=bytes([x]);return ()
  v=self.v;self.v=b''
  if v and x==59:return (v,)
  return ()
def run():
 rng=random.Random(735)
 docs=[bytes(rng.choices([49,50,51,52,32,10,59,45],k=50+i%15)) for i in range(30)];b=WB(docs[:10],3)
 wires=[b'',b'VX1\x01\0\xbe',b'VX1\x02\0\x8d',b'VX1\x03\x02\x0b\x02\x00\xad\x21\x01\x01\x5f']
 E=0.;M=0.;C=0
 for wire in wires:
  for doc in docs[10:]:
   f=P();events=[]
   for t,x in enumerate(doc,1):events +=[(t,v) for v in f.feed(x)]
   rows,L=extract(doc,b,events);a=parse(wire);ref=L
   for g,y,c,lp,h,p in rows:
    v,r=choice(a,g,h,p);ref+=logratio(lp,v,y,r,c)
   rd=Memory(wire,P());real=0.
   for t,x in enumerate(doc):
    v=b.vector(doc[:t]);z=rd.vec(v);q=rd.observe(x,v);M=max(M,abs(math.fsum(z)-1));real+=math.log(q);assert abs(q-z[x])<1e-14
   E=max(E,abs(real-ref));C+=1
 assert E<2e-10 and M<1e-12
 return {'fixture_models_times_docs':C,'max_absolute_full_doc_L_error':E,'max_mass_error':M}
if __name__=='__main__':print(run())