"""Explicit prior Q/A-role baseline, NOT learner: fixed LF/double-LF line
counter, numeric arms at line1 and natural arm at line2, actual raw causal
stream (no evaluator domain IDs). Same proper module ABI and common gate.
"""
from mixed_frame_phase73_model import *
@dataclass
class KnownFrame:
 base:bytes
 modules:tuple
 gate:tuple
 def wire(self):
  assert self.modules==tuple(sorted(set(self.modules)))and all(x>0 for x in self.gate);return b'FRK1'+field(self.base)+put(len(self.modules))+b''.join(field(z)for z in self.modules)+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'FRK1';B,p=readfield(z,4);n,p=get(z,p);A=[]
  for _ in range(n):w,p=readfield(z,p);read_module(w);A.append(w)
  a,p=get(z,p);b,p=get(z,p);M=cls(B,tuple(A),(a,b));assert p==len(z)and M.wire()==z;return M
 @cached_property
 def decoded(self):return tuple(map(read_module,self.modules))
 def table(self,raw):
  R=[];p=0;lines=[];matched=0;active=0;multi=0
  for i,c in enumerate(raw):
   if c!=10:continue
   w=raw[p:i];p=i+1
   if not w:lines=[];continue
   lines.append(w)
   if len(lines)>2 or p>=len(raw):continue
   A=[]
   for M in self.decoded:
    if arity(M)!=len(lines):continue
    L=native(M,tuple(lines),1 if isinstance(M,NL)else 0)
    if L is not None:A.append(native_match(raw,p,L))
   if not A:continue
   T=Counter();active+=1;multi+=len(A)>1
   for Q in A:
    for k,v in Q.items():T[k]+=v/len(A)
   R.append((p,T));matched+=bool(T)
  return ns_wire(R),dict(active=active,matched=matched,simultaneous=multi)
