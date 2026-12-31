"""Safe missing-object law. Optional full causal replay is independent; no sensor of hidden donor.
Dense integer numerator vector is a reference not an optimized kernel; arithmetic precise for supplied
integer background counts (which must include any lexical component)."""
from fractions import Fraction as F
from tape_sources import TapeSources

class MissingLaw(TapeSources):
 def __init__(self,program,shared_raw):
  super().__init__(program,shared_raw);self.mask={r:0 for r in self.ns};self.longest={r:0 for r in self.ns};self.workmask=0
 def lookup(self,h,role,closed_hi):return None
 def _close(self):
  if self.start is not None and self.h is not None and self.role in self.ns:
   v=self.role
   if self.mode==1:self.mask[v]|=self.workmask;self.longest[v]=max(self.longest[v],self.end-self.start)
  # mode2 alternative donor may be latest lexical payload from a previous writer with NO active handle.
  if self.start is not None and self.mode==2 and self.role in self.ns:
   v=self.role;self.mask[v]|=self.workmask;self.longest[v]=max(self.longest[v],self.end-self.start)
  super()._close()
 def _start(self,c):
  super()._start(c);self.workmask=0;v=self.role
  self.can=self.ok and self.h is not None and not self.eq(self.owner.get(v),self.h)
 def observe(self,c):
  was=self.start;super().observe(c)
  if self.start is not None and self.start==was and self.role in self.ns:self.workmask|=1<<c
 def ambiguity(self):
  if self.start is None or not self.can:return 0,0,0
  r=self.longest[self.role]-(self.end-self.start);s=self.mask[self.role];return (self.ok,s,r) if r>0 and s else (0,0,0)

def envelope(freq,j,mask):
 # f_B >0, supply sound possibly-overapproximating mask and optional silence; exact optimal for THIS family.
 if len(freq)==0 or any(not isinstance(n,int) or n<=0 for n in freq) or not isinstance(j,int) or not 0<=j<=255 or mask<0 or mask>>len(freq):raise ValueError('law')
 T=sum(freq);u=[256*f+(j*(T-f) if mask>>y&1 else 0) for y,f in enumerate(freq)]
 D=sum(u);return u,D,F(D,256*T)

def nofetch_factor(freq,j,mask,remaining):
 # Upper bound on multiplicative full/robust ratio through the end of THIS pending run. Future frequency
 # total T assumed fixed and all cells >=1. This constraint is part of finite coder ABI; not inferred.
 if remaining<0:raise ValueError('remaining')
 u,D,z=envelope(freq,j,mask)
 if not remaining:return F(1)
 s=mask.bit_count();T=sum(freq);m=len(freq)
 # least possible B(S) under T integer frequencies >=1 (B(S)=1 when it is the whole alphabet).
 lo=T if s==m else s
 future=F(256*T+j*(s*T-lo),256*T)
 return z*future**(remaining-1)
