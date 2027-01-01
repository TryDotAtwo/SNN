"""Exact all-string physical projection of learned content types or raw
identity for a selected shared query/start/end operation. Retain only
needed leaf codes and actual distributional overrides that change
projected output; generic other fallback, separate physical sentinels.
"""
from raw_context_type_tree import Leaf,Node,project,wire_project,type_of,read
from causal_native_package import Reader,blob,finish
from recovered_source_base import u
from fractions import Fraction as F
from functools import lru_cache
class Codec:
 def __init__(self,vocabulary,tree,types,overrides=None):
  self.V=tuple(vocabulary);self.T=tree;self.K=types;self.overrides={}if overrides is None else dict(overrides)
 @lru_cache(None)
 def projection(self,mode,selected):
  # selected actual real output codes sorted; BOS/EOS sentinels
  # physically separate from raw string domain and typed output.
  ids=tuple(sorted(set(selected)));mapping={v:i+1 for i,v in enumerate(ids)}
  if mode=='identity':
   T=Leaf(0);sent={}
   for k in reversed(ids):
    if k<len(self.V):T=Node(2,self.V[k],Leaf(mapping[k]),T)
    else:sent[k-len(self.V)]=mapping[k]
   p=b'RCT2'+T.wire(True);o=()
  else:
   sent={k-self.K:mapping[k]for k in ids if k>=self.K}
   m={k:mapping[k]for k in ids if k<self.K};p=wire_project(self.T,m)
   o=[]
   if mode=='distributional':
    for w,v in sorted(self.overrides.items()):
     a=type_of(self.T,w);b=m.get(v,0)
     if m.get(a,0)!=b:o.append((w,b))
  # Physical standalone projection typed with sentinel mapping and
  # exact overrides. Unseen raw strings use projected tree.
  cp=b'RTP1'+blob(p)+u(len(sent))+b''.join(u(k)+u(v)for k,v in sorted(sent.items()))+u(len(o))+b''.join(blob(w)+u(v)for w,v in o)
  return cp,mapping
 def wire(self,mode,q,a,b,rate):
  g=F(rate);assert 0<g<=1
  cp,m=self.projection(mode,tuple(x for x in (q,a,b)if x is not None))
  return b'TCP1'+blob(cp)+bytes([q is not None])+(u(m[q])if q is not None else b'')+u(m[a])+u(m[b])+u(g.numerator)+u(g.denominator)
def read_overrides(z):
 R=Reader(z);assert R.raw(4)==b'RTO1';D={}
 for _ in range(R.uint()):
  k=R.blob();v=R.uint();assert k not in D;D[k]=v
 cp=b'RTO1'+u(len(D))+b''.join(blob(k)+u(v)for k,v in sorted(D.items()))
 finish(R,cp);return D
