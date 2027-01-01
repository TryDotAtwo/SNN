"""Physical portable raw-byte type tree and exact reduced projection.
RCT1 leaves are actual depth-first IDs. RCT2 explicit output labels
supports only needed types + generic other; structural simplification
preserves all-string semantics, including unseen raw fragments.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import Reader,blob,finish
from recovered_source_base import u
@dataclass(frozen=True)
class Leaf:
 value:int
 def wire(self,explicit):return b'\0'+(u(self.value)if explicit else b'')
@dataclass(frozen=True)
class Node:
 kind:int
 pattern:bytes
 yes:object
 no:object
 def __post_init__(self):
  if self.kind not in (0,1,2)or type(self.pattern)is not bytes:raise ValueError('actual raw type predicate')
 def wire(self,explicit):return b'\1'+bytes([self.kind])+blob(self.pattern)+self.yes.wire(explicit)+self.no.wire(explicit)
def type_of(T,w):
 assert type(w)is bytes
 while type(T)is Node:
  p=T.pattern;k=T.kind;a=w.startswith(p)if k==0 else w.endswith(p)if k==1 else w==p
  T=T.yes if a else T.no
 return T.value
def read(z):
 R=Reader(z);tag=R.raw(4);assert tag in (b'RCT1',b'RCT2');explicit=tag==b'RCT2';n=0
 def rec():
  nonlocal n
  t=R.raw(1)[0]
  if t==0:
   k=R.uint()if explicit else n;n+=1;return Leaf(k)
  assert t==1;k=R.raw(1)[0];p=R.blob();return Node(k,p,rec(),rec())
 T=rec();finish(R,tag+T.wire(explicit));return T
def project(T,mapping,default=0):
 # Exact all-string output substitution and structural collapse.
 if type(T)is Leaf:return Leaf(mapping.get(T.value,default))
 a=project(T.yes,mapping,default);b=project(T.no,mapping,default)
 return a if a==b else Node(T.kind,T.pattern,a,b)
def wire_project(T,mapping,default=0):
 z=project(T,mapping,default);return b'RCT2'+z.wire(True)
