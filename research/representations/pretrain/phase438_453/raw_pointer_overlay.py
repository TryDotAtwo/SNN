"""Contextual physical RPT3 pointer operation overlay for RNS2 owner.
Complete old PPM/JLG/STOP model is stored once in the enclosing
RNS3 checkpoint. Provider QOP1 means actual preceding query field's
observed recalled earlier-field occurrence posterior, not target.
Context CDP1 is all completed prior fields excluding that last field.
Uniform expert0 uses all prior fields. Invalid shifts fallback uniform.
"""
from fractions import Fraction as F
from functools import reduce
from math import gcd
from relative_pointer_matrix import Column
from causal_native_package import Reader,blob,finish
from recovered_source_base import u

def zig(d):return 2*d if d>=0 else -2*d-1
def unzig(d):return d//2 if d%2==0 else -(d//2)-1
class Overlay:
 def __init__(self,row):
  self.row=tuple(row);assert self.row and tuple(c for c,w in self.row)==tuple(sorted({c for c,w in self.row}))and all(type(w)is int and w>0 for c,w in self.row);d=reduce(gcd,(w for c,w in self.row));self.row=tuple((c,w//d)for c,w in self.row)
 def wire(self):
  if self.row==((Column(0,0),1),):return b''
  p=b'QOP1'if any(c.kind==1 for c,w in self.row)else b'';d=b'CDP1'if any(c.kind==2 for c,w in self.row)else b''
  return b'RPT3'+blob(p)+blob(d)+u(len(self.row))+b''.join(bytes((c.kind,))+u(zig(c.offset))+u(w)for c,w in self.row)
 @classmethod
 def read(cls,z):
  if not z:return cls(((Column(0,0),1),))
  R=Reader(z);assert R.raw(4)==b'RPT3';p,d=R.blob(),R.blob();row=tuple((Column(R.raw(1)[0],unzig(R.uint())),R.uint())for _ in range(R.uint()));Q=cls(row);finish(R,Q.wire());return Q
 def starts(self,fields,anchors):
  assert isinstance(fields,tuple)and len(fields)>=2;assert not anchors or sum(p for f,j,p in anchors)==1;N=sum(len(s)+1 for s in fields);domain=range(len(fields)-1);ND=sum(len(fields[f])+1 for f in domain);T=sum(w for c,w in self.row);U=F(0);A={}
  def add(f,j,p):A[f,j]=A.get((f,j),F(0))+p
  for c,w in self.row:
   r=F(w,T)
   if c.kind==0:U+=r;continue
   if c.kind==1:
    valid=F(0)
    for f,j,p in anchors:
     assert f in domain and 0<=j<=len(fields[f])and p>0;q=j+c.offset
     if 0<=q<=len(fields[f]):valid+=p;add(f,q,r*p)
    U+=r*(1-valid)
   else:
    valid=0
    for f in domain:
     for j in range(len(fields[f])+1):
      q=j+c.offset
      if 0<=q<=len(fields[f]):valid+=1;add(f,q,r/ND)
    U+=r*(1-F(valid,ND))
  assert U+sum(A.values())==1
  return U/N,A
