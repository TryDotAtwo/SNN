"""Whole-numeral source with an exact raw-byte interface. It preserves digit-run onset and, conditional on ending, the ordinary delimiter distribution. Only ASCII digit runs; no gold boundaries at inference."""
import math
DIG=frozenset(range(48,58))
class Run:
 def __init__(self):
  self.inside=False;self.l=0.;self.r=0.;self.v=b'';self.k=0
 def parts(self,B,x,v,a):
  # v,a supplied from causal mutable memory BEFORE looking at x, ignored while run in progress.
  if not self.inside:
   if x not in DIG or not v:return B[x],0.
   sd=sum(B[c] for c in DIG);return (1-a)*B[x],a*sd if v[0]==x else 0.
  if self.k<len(self.v):native=self.r if self.v[self.k]==x else 0.
  else:native=(self.r*B[x]/sum(B[i] for i in range(256) if i not in DIG)) if x not in DIG and self.r else 0.
  return self.l*B[x],native
 def vec(self,B,v=b'',a=0.):
  if v and (not all(x in DIG for x in v) or not 0<=a<1):raise ValueError('positive fallback and one raw digit spelling')
  if not self.inside:
   out=list(B)
   if v and a:
    for x in DIG:out[x]*=(1-a)
    out[v[0]]+=a*sum(B[x] for x in DIG)
   return out
  out=[self.l*p for p in B]
  if self.r:
   if self.k<len(self.v):out[self.v[self.k]]+=self.r
   else:
    scale=self.r/sum(B[x] for x in range(256) if x not in DIG)
    for x in range(256):
     if x not in DIG:out[x]+=scale*B[x]
  return out
 def observe(self,x,B,v=b'',a=0.):
  b,h=self.parts(B,x,v,a);p=b+h
  if x in DIG:
   if not self.inside:self.v=v;self.k=0
   self.inside=True;self.k+=1;self.l=b/p;self.r=h/p
  else:self.inside=False;self.v=b'';self.k=0;self.l=self.r=0.
  return p
def logratio(log_cond,atom,observed,rate,closed):
 """Complete-run or final cylinder relative to unmodified raw BG. log_cond is log base likelihood of that same run event conditional on digit start; on censorship no ending probability enters."""
 hit=(atom==observed if closed else atom.startswith(observed)) if atom else False
 if not atom or rate==0:return 0.
 l=math.log1p(-rate)
 if not hit:return l
 r=math.log(rate)-log_cond;m=max(l,r);return m+math.log(math.exp(l-m)+math.exp(r-m))
