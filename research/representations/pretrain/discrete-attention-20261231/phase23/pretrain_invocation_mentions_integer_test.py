"""Explicit enumeration of hidden reset/directional *components* (not just occurrence paths) validates five EM moments."""
import itertools
from fractions import Fraction as F
from mention_index import Mentions
from mention_pointer import PostingPlan
from mention_integer import score
def oracle(H,y,q,g,h):
 n=len(H);r=[F(q,256)**j for j in range(n)];r=[v/sum(r) for v in r];u=F(g,256);v=(1-u)*F(h,256);z=1-u-v
 Z=F();stats=[F() for _ in range(5)]
 def go(i,j,prob,S):
  nonlocal Z
  if i==len(y):
   Z+=prob
   for k in range(5):stats[k]+=prob*S[k]
   return
  for d,f,c in ((-1,u,0),(1,v,1),(0,z,2)):
   reset=not d or not 0<=j+d<n
   choices=enumerate(r) if reset else [(j+d,F(1))]
   for k,p in choices:
    if H[k]!=y[i]:continue
    a=S.copy();a[c]+=1;a[3]+=int(reset);a[4]+=k*int(reset);go(i+1,k,prob*f*p,a)
 for j,p in enumerate(r):
  if H[j]==y[0]:go(1,j,p,[0,0,0,1,j])
 return Z,tuple(a/Z for a in stats) if Z else None
def check():
 a=bytearray();I=Mentions(a,15,1024)
 for k in b'1,2,1,01,2!':a.append(k);I.observe(k)
 c=I.cut();H=[I.literal(s) for s in I.stream(c)][::-1];n=0
 for k in ((1,0,255),(256,255,255),(198,57,32)):
  for L in (1,2,3):
   for y in itertools.product((b'1',b'2',b'01',b'3'),repeat=L):
    v,r=oracle(H,y,*k);P=PostingPlan(I,c,y,4)
    assert score(I,c,y,*k,postings=P,stats=True)==(v,r);n+=1
 # q=1/256, unique match at old rank200; positive mathematical law even when conversion rounds to 0.
 raw=bytearray();I=Mentions(raw)
 for x in b'7,'+b'1,'*200:raw.append(x);I.observe(x)
 tiny,_=score(I,I.cut(),(b'7',),1,0,0);assert tiny>0 and float(tiny)==0
 return dict(component_and_posterior_stats_exact=n,old_rank=200,positive_tail_denominator_bits=tiny.denominator.bit_length(),binary64_tail=float(tiny))
if __name__=='__main__':print(check())
