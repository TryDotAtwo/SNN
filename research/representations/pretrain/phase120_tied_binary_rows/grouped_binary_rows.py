"""General robust common Bernoulli parameter; exact arbitrary default rows.
Each row (b,Slo,Shi,Clo,Chi), b in [0,1]. Old posterior support at b=0/1
must be exact; nondefault candidate charged externally by actual code.
"""
from fractions import Fraction as F
from phase119_hazard_select import lg
from collections import defaultdict

def peak(rows):
 # Within a default interval Q_lower(h)=A log h+B log(1-h)+K.
 # Coefficient changes at a default are monotone derivative jumps.
 events=defaultdict(lambda:[F(0)]*4);A=B=F(0)
 for b,s0,s1,c0,c1 in rows:
  b,s0,s1,c0,c1=map(F,(b,s0,s1,c0,c1));assert 0<=b<=1 and 0<=s0<=s1 and 0<=c0<=c1
  if b==0:assert s1==0;B+=c1;continue
  if b==1:assert c1==0;A+=s1;continue
  A+=s1;B+=c0;events[b][0]+=s0-s1;events[b][1]+=c1-c0
 last=F(0)
 for b,(a,c,_,__) in sorted(events.items()):
  if A+B and A/(A+B)<=b:return max(last,A/(A+B))
  left=A*(1-b)-B*b;AA=A+a;BB=B+c;right=AA*(1-b)-BB*b
  if left>=0>=right:return b
  A,B=AA,BB;last=b
 return max(last,A/(A+B))if A+B else last

def qlower(rows,h,p,upper_eval=False):
 """Directed enclosure of robust LOWER objective, not upper over true count set."""
 h=F(h);out=F(0)
 for b,s0,s1,c0,c1 in rows:
  b,s0,s1,c0,c1=map(F,(b,s0,s1,c0,c1))
  if h==b:continue
  S,C=(s0,c1)if h>b else(s1,c0)
  if b in (0,1):
   if b==0:
    assert s1==0
    if h==1 and C:return None
    if C:out+=C*lg(1-h,p,upper_eval)
   else:
    assert c1==0
    if h==0 and S:return None
    if S:out+=S*lg(h,p,upper_eval)
   continue
  if h==0 and S or h==1 and C:return None
  if S:out+=S*lg(h/b,p,upper_eval)
  if C:out+=C*lg((1-h)/(1-b),p,upper_eval)
 return out
