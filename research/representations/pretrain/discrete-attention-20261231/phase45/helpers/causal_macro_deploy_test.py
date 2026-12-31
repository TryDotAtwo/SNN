"""Exact source-only streaming/batch consistency, no FIT replay."""
from causal_macro_natural import *
from causal_macro_deploy import Decoder,PPM
from math import prod
import json,struct
def checks():
 C=Counter();raw=bytes.fromhex("616262616161626361626361616262616362")
 base=b"PPM1"+struct.pack("<BI",4,2+13*len(raw))
 pp=PPM(base);P,_,_=ppm_scalar(raw,4,2+13*len(raw))
 for i,y in enumerate(raw):
  assert pp.scalar(y)==F(*P[i]);law=pp.law();assert law[y]==pp.scalar(y)and sum(law)==1;pp.observe(y);C["ppm"]+=1
 for o,M,suf in [((("ref",0),("ref",1),("op",0,(0,))),3,b""),((("ref",0),("ref",0)),2,b"a"),((("ref",0),("ref",1),("ref",0),("ref",1)),2,b"ba")]:
  w=pack(o,M,suf,53);d=Decoder(base+w);z=F(1)
  for i,y in enumerate(raw):
   p=d.prob(y);v=d.vec();assert p==v[y];assert d.greedy()==max(range(256),key=lambda k:(v[k],-k));q=d.observe(y);assert q==p;z*=p;C["stream"]+=1
   if i+1 in (1,4,9,len(raw)):
    a=Arithmetic(64);e,m,L=compile_events(raw[:i+1],P[:i+1],o,M,suf,Index(raw[:i+1]),a);q=exact_sparse(e,m,53,a);assert q.contains(z/prod(F(*x)for x in P[:i+1]));C["batch"]+=1
  d.reset();assert d.W=={("boundary",):F(1)}and not d.base.raw;C["reset"]+=1
  # Genuine all-byte generation by exact sparse conditional law.
  y=d.sample(__import__("random").Random(3));assert len(d.base.raw)==1 and d.base.raw[0]==y;C["sample"]+=1
 # Cap-drop model law remains proper all future; physical arena semantic
 # record count never exceeds limit (actual reference source logic).
 d=PPM(b"PPM1"+struct.pack("<BI",4,7))
 for y in raw:
  v=d.law();assert v[y]==d.scalar(y)and sum(v)==1;d.observe(y);assert d.used<=7;C["drop"]+=1
 assert d.dropped>0
 w=pack((("ref",0),("ref",0)),3,b"",53);d=Decoder(base+w,state_cap=1)
 try:d.observe(0)
 except MemoryError:assert not d.base.raw and d.W=={("boundary",):F(1)};C["refusal"]+=1
 else:raise AssertionError("state cap")
 return dict(C)
if __name__=="__main__":print(json.dumps(checks(),sort_keys=True))
