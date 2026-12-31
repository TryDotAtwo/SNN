"""Exact signed raw event reward over proper laws with finite mass intervals.
Laminar prefix/stop tree flow, rational concave marginal segment merge.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from operator_price import Event,value
@dataclass
class Curve:
 lo:F
 hi:F
 base:F
 segments:list # positive lengths, nonincreasing slopes
 def __post_init__(self):
  assert 0<=self.lo<=self.hi and sum(d for d,r in self.segments)==self.hi-self.lo
  assert all(d>0 for d,r in self.segments)and all(a[1]>=b[1]for a,b in zip(self.segments,self.segments[1:]))
 def at(self,m):
  m=F(m);assert self.lo<=m<=self.hi
  v=self.base;r0=m-self.lo
  for d,r in self.segments:
   a=min(d,r0);v+=a*r;r0-=a
   if not r0:break
  assert not r0;return v
def unit(lo,hi,slope):
 l,u,c=map(F,(lo,hi,slope));assert 0<=l<=u<=1
 return Curve(l,u,l*c,[(u-l,c)]if u>l else[])
def combine(curves,bounds,prefix_reward):
 L=sum(c.lo for c in curves);U=sum(c.hi for c in curves);base=sum(c.base for c in curves);a=max(L,F(bounds[0]));b=min(U,F(bounds[1]))
 if a>b:return None
 s=sorted((z for c in curves for z in c.segments),key=lambda x:x[1],reverse=True)
 trim=a-L;take=b-a;out=[];c=F(prefix_reward)
 for d,r in s:
  u=min(d,trim);base+=u*r;trim-=u;d-=u
  if trim:continue
  u=min(d,take)
  if u:
   v=r+c
   if out and out[-1][1]==v:out[-1]=(out[-1][0]+u,v)
   else:out.append((u,v))
   take-=u
  if not take and not trim:break
 assert not trim and not take
 return Curve(F(a),F(b),F(base)+a*c,out)
def allocate(curves,m):
 V=[c.lo for c in curves];left=F(m)-sum(V);assert left>=0
 s=sorted(((r,d,i)for i,c in enumerate(curves)for d,r in c.segments),key=lambda x:x[0],reverse=True)
 for r,d,i in s:
  a=min(left,d);V[i]+=a;left-=a
  if not left:break
 assert left==0 and all(c.lo<=v<=c.hi for c,v in zip(curves,V));return V
def solve(events,bounds,alphabet=tuple(range(256)),maximize=True,witness=True):
 """Exact maximum/minimum proper law over ALL finite raw strings satisfying
 prefix/stop intervals; returns infeasible iff no such proper law exists.
 """
 A=tuple(sorted(set(alphabet)));allowed=set(A);assert all(0<=b<=255 for b in A)
 T=[{}];pr=[F(0)];sr=[F(0)];pb=[(F(0),F(1))];sb=[(F(0),F(1))]
 def node(s):
  u=0
  for b in s:
   if b not in T[u]:
    T[u][b]=len(T);T.append({});pr.append(F(0));sr.append(F(0));pb.append((F(0),F(1)));sb.append((F(0),F(1)))
   u=T[u][b]
  return u
 sgn=1 if maximize else -1
 for e,z in events.items():
  assert isinstance(e,Event)
  if any(b not in allowed for b in e.raw):continue
  u=node(e.raw)
  if e.kind=='prefix':pr[u]+=sgn*F(z)
  else:sr[u]+=sgn*F(z)
 for e,z in bounds.items():
  l,h=map(F,z);assert 0<=l<=h<=1 and isinstance(e,Event)
  if any(b not in allowed for b in e.raw):
   if l:return None
   continue
  i=node(e.raw)
  if e.kind=='prefix':pb[i]=(l,h)
  else:sb[i]=(l,h)
 if not pb[0][0]<=1<=pb[0][1]:return None
 pb[0]=(F(1),F(1));cur=[None]*len(T);children=[None]*len(T);segments=0
 for u in range(len(T)-1,-1,-1):
  V=[('stop',None,unit(*sb[u],sr[u]))]
  b=next((b for b in A if b not in T[u]),None)
  if b is not None:V.append(('outside',b,unit(0,1,0)))
  for b,j in T[u].items():V.append(('child',(b,j),cur[j]))
  c=combine([v[2]for v in V],pb[u],pr[u])
  if c is None:return None
  cur[u]=c;children[u]=V;segments+=len(c.segments)
 ans=cur[0].at(F(1));W=None
 if witness:
  W=defaultdict(F);Q=[(0,b'',F(1))]
  while Q:
   i,h,m=Q.pop();V=children[i];a=allocate([v[2]for v in V],m)
   assert sum(v[2].at(k)for v,k in zip(V,a))+m*pr[i]==cur[i].at(m)
   for (typ,z,_),k in zip(V,a):
    if not k:continue
    if typ=='stop':W[h]+=k
    elif typ=='outside':W[h+bytes([z])]+=k
    else:
     b,j=z;Q.append((j,h+bytes([b]),k))
  assert sum(W.values())==1 and all(v>0 for v in W.values())
  assert sum(v*value(y,events)for y,v in W.items())==sgn*ans
  for e,(l,u)in bounds.items():
   p=sum(v for y,v in W.items()if e.contains(y));assert l<=p<=u
  W=dict(W)
 return dict(value=sgn*ans,witness=W,nodes=len(T),retained_segments=segments)
def joint_reward_interval(reward,bounds,alphabet=tuple(range(256)),witness=True):
 """Group actual identical observable contexts BEFORE coupling event masses."""
 E=defaultdict(dict);B=defaultdict(dict)
 for (x,e),v in reward.items():E[x][e]=F(v)
 for (x,e),v in bounds.items():B[x][e]=tuple(map(F,v))
 lo=hi=F(0);proof={};nodes=segments=0
 for x in set(E)|set(B):
  a=solve(E[x],B[x],alphabet,False,witness);b=solve(E[x],B[x],alphabet,True,witness)
  if a is None or b is None:return None
  lo+=a['value'];hi+=b['value'];proof[x]=(a,b);nodes+=b['nodes'];segments+=a['retained_segments']+b['retained_segments']
 return dict(lower=lo,upper=hi,proof=proof,nodes=nodes,segments=segments)

