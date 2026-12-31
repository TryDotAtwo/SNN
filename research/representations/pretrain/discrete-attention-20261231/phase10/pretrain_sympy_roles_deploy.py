"""Portable SHA-independent raw role parser and normalized finite-rate probabilistic consumer.
Does not build a hidden AST. Base law is supplied by the caller and can have arbitrary causal state.
"""
from pretrain_raw_tree_prefix import Prefix
def readwire(w):
 if not w:return None,0.,[]
 if len(w)<7 or w[:4]!=b'RTS1' or w[4]>2 or w[5]==0 or len(w)!=7+2*w[6] or len(set(w[7:]))!=2*w[6]:raise ValueError('RTS1')
 return ('stack','clear','sticky')[w[4]],w[5]/256,list(zip(w[7::2],w[8::2]))
class Source:
 def __init__(self,w):
  self.mode,self.a,self.ps=readwire(w);self.U=dict(self.ps);self.V=set(self.U.values());self.s=[]
 def vec(self,B):
  if not self.s:return list(B)
  q=list(B);a=self.a;top=self.s[-1];mass=sum(q[v] for v in self.V)
  for v in self.V:q[v]*=1-a
  q[top]+=a*mass;return q
 def observed_log_ratio(self,y,B):
  import math
  if not self.s or y not in self.V:return 0.
  return math.log1p(self.a*((sum(B[v] for v in self.V)/B[y] if self.s[-1]==y else 0.)-1))
 def observe(self,b):
  if b in self.U:
   if self.mode=='stack':self.s.append(self.U[b])
   else:self.s[:]=[self.U[b]]
  elif b in self.V and self.s and self.mode!='sticky':self.s.pop()
def tree(w):
 mode,rate,pairs=readwire(w)
 if mode not in ('stack',None):raise ValueError('a one-register model is not a stack parser')
 return Prefix(pairs)
