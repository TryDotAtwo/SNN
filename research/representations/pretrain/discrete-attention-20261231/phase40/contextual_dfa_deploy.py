"""Portable exact PDC1 context-conditioned controller, preserving PDA1 law.
The override uses pre-observation causal context and state."""
from pathlib import Path
from collections import Counter
import struct,sys,json,hashlib
from predictive_dfa_deploy import Decoder
from integer_attention_deploy import pack
class PDC(Decoder):
 def __init__(self,cp):
  assert cp[:4]==b'IAC1';n=struct.unpack_from('<I',cp,4)[0];m=cp[8+n:];assert m[:4]==b'PDC1'
  a=struct.unpack_from('<H',m,4)[0];inner=m[6:6+a];p=6+a;r=struct.unpack_from('<H',m,p)[0];p+=2;assert len(m)==p+5*r
  super().__init__(cp[:8+n]+inner);self.rules={}
  for s,q,y,v in struct.iter_unpack('<BHBB',m[p:]):
   key=(s,q,y);assert 0<=s<len(self.f)and q<self.K and v<len(self.f)and key not in self.rules and v!=self.f[s][y];self.rules[key]=v
  self.applied=0
 def observe(self,y):
  q=self.key();s0=self.s;v=self.rules.get((s0,q,y),self.f[s0][y]);self.applied+=((s0,q,y) in self.rules);super().observe(y);self.s=v
def verify(base,m,event,output):
 cp=pack(base,m);d=PDC(cp);raw=Path(event).read_bytes();K,T=struct.unpack_from('<II',raw);assert K==d.K
 N=Counter();C=Counter();s=0;first=None;vector_checks=0;observed=0
 for t,(q,y,b) in enumerate(struct.iter_unpack('<HBQ',raw[8:])):
  assert d.key()==q and d.s==s and d.base()[y]==b;key=(q,s);e=d.e[q];a=1<<max(e,0);k=1<<max(-e,0)
  n=a*b+(k*C[key,y]<<64);den=(a+k*N[key])<<64
  if (s,q,y) in d.rules and first is None:first=t
  if t<256 or (first is not None and first<=t<first+256):
   x,z=d.exact();assert x[y]==n and z==den;vector_checks+=1
  s=d.rules.get((s,q,y),d.f[s][y]);C[key,y]+=1;N[key]+=1;d.observe(y);assert d.s==s;observed+=1
  if first is not None and t>=first+255:break
 assert first is not None and observed>=first+1
 Path(output).write_bytes(cp);print(json.dumps(dict(full_cp_bytes=len(cp),module_bytes=len(m),events_checked=observed,full_256_normalization_checks=vector_checks,first_actual_rule_event=first,rule_applied=d.applied,sha=hashlib.sha256(cp).hexdigest())))
if __name__=='__main__':verify(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]).read_bytes(),sys.argv[3],sys.argv[4])
