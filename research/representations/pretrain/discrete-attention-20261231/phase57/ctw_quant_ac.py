"""CTQ arbitrary positive weight AC consumers; same exact route
compiler, no accidental KT pseudocount interpretation."""
from ctw_ac import Compiled
from ctw_mdl import F,Z,O
class QCompiled(Compiled):
 def prob_n_d(self):
  i,w=self.context();return i,w[1],sum(w)
 def predict_bit(self,b=1):
  if b not in(0,1):raise ValueError("bit")
  _,w=self.context();return F(w[b],sum(w))
 def vec(self):
  if self.phase:raise ValueError("phase")
  Q=[(self.state,O)]
  for p in range(8):
   R=[]
   for s,u in Q:
    w=self.rows[self.out[s*8+p]]
    for b in(0,1):R.append((self.ch[b][s],u*F(w[b],sum(w))))
   Q=R
  return tuple(w for s,w in Q)
 def mask_mass(self,mask):
  if self.phase or type(mask)!=int or mask<0 or mask>>256:raise ValueError("mask")
  Q=[(self.state,0,mask,O)];z=Z
  while Q:
   s,p,M,u=Q.pop();n=1<<(8-p)
   if M==(1<<n)-1:z+=u;continue
   if not M:continue
   d=n//2;V=(M&((1<<d)-1),M>>d);w=self.rows[self.out[s*8+p]]
   for b,k in enumerate(V):
    if k:Q.append((self.ch[b][s],p+1,k,u*F(w[b],sum(w))))
  return z

