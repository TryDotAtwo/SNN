"""Exact finite version-space certificate for common-location empirical
quantile pair and clipped/unclipped affine floor readout. Source inputs
are already sound inferred profiles, not heldout. No target reducer.
"""
from fractions import Fraction as F
from learned_quantile_encoding import feature_menu,quantile,simplest
from learned_quantile_shared import source_interval
from itertools import product
from pathlib import Path
import json
# Constraints lower <= b+d*w < upper (one side absent at clipping edge).
def constraints(C,U,V,Y,clipped):
 L={};H={}
 for u,v,y in zip(U,V,Y):
  d=u-v;t=y-v
  if not clipped or y>0:L[d]=max(t,L.get(d,t))
  if not clipped or y<C-1:H[d]=min(t+1,H.get(d,t+1))
 return L,H

def feas(L,H):
 lo=F(0);hi=F(1);lc=hc=True
 for d,a in L.items():
  for e,b in H.items():
   c=e-d;t=b-a
   if c==0:
    if t<=0:return None
   else:
    q=F(t,c)
    if c>0 and q<=hi:hi=q;hc=False
    if c<0 and q>=lo:lo=q;lc=False
   if lo>hi or lo==hi and not(lc and hc):return None
 w=simplest(lo,hi,lc,hc)
 if w is None:return None
 a=max((F(q)-d*w for d,q in L.items()),default=None);b=min((F(q)-d*w for d,q in H.items()),default=None)
 z=F(0)if (a is None or a<=0)and(b is None or 0<b)else a if b is None else b-1 if a is None else simplest(a,b,True,False)
 assert z is not None and all(z+d*w>=a for d,a in L.items())and all(z+d*w<b for d,b in H.items())
 return w,z

def bins(C,L,H,u,v,clipped):
 R=[]
 for y in range(C):
  d=u-v;t=y-v;a=dict(L);b=dict(H)
  if not clipped or y>0:a[d]=max(t,a.get(d,t))
  if not clipped or y<C-1:b[d]=min(t+1,b.get(d,t+1))
  if feas(a,b)is not None:R.append(y)
 return R

def run(C,rows):
 P=[n for n,y in rows];Y=[y for n,y in rows];ends={F(0),F(1)}
 for n in P:
  a=0
  for x in n:a+=x;ends.add(F(a,sum(n)))
 E=sorted(ends);probes=sorted(ends|{simplest(a,b)for a,b in zip(E,E[1:])});J={}
 for clip in (False,True):
  classes={};allq=0
  for p in probes:
   for a,b in product((False,True),repeat=2):
    U=tuple(quantile(n,p,a)for n in P);V=tuple(quantile(n,p,b)for n in P);key=(a,b,U,V)
    if key in classes:continue
    L,H=constraints(C,U,V,Y,clip);f=feas(L,H);allq+=1
    if f is None:continue
    # Both source cells recovered exactly, not extrapolate a single probe.
    A=source_interval(P,U,a);B=source_interval(P,V,b);I=A.intersect(B);assert I is not None
    pairs=[(u,v)for u in range(C)for v in range(C)if (u==v if a==b or I.lo==I.hi and I.lo in (0,1)else u<=v if not a else u>=v)]
    V0=[(u,v,bins(C,L,H,u,v,clip))for u,v in pairs];assert all(q for u,v,q in V0)
    classes[key]=dict(tie_modes=[a,b],location=I.as_json(),pairs=len(pairs),ambiguous=[dict(u=u,v=v,values=q)for u,v,q in V0 if len(q)>1],singletons=sum(len(q)==1 for u,v,q in V0),table=[dict(u=u,v=v,values=q)for u,v,q in V0])
  J['clipped'if clip else'unclipped']=dict(offers=allq,feasible_classes=len(classes),classes=list(classes.values()))
 return J
if __name__=='__main__':
 r=json.load(open('learned_constraint_phase66_private.json'));P=[(tuple(n),y)for n,y in r['profiles']];J=run(len(r['coordinate']),P);Path('learned_quantile_version_cert.json').write_text(json.dumps(J,indent=2));print({k:(v['offers'],v['feasible_classes'],[(x['location'],x['tie_modes'],x['singletons'],len(x['ambiguous']))for x in v['classes']])for k,v in J.items()})
