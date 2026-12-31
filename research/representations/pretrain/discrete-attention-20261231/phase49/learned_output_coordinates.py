"""Discover reversible output-coordinate charts with paid delimiter identity.

Raw source routes only by source length and learned projection, never target
length or gold delimiters at inference. All observed output token delimiters
form the finite menu; no claim unrestricted segmentation optimum.
"""
from functional_support_learner import fit_pairs,wire_model,read_model,decode_model
from affine_address_template import uv,encstr
import time
def split(y,d):
 if d is None:return tuple(y)
 out=[[]]
 for t in y:
  if t==d:out.append([])
  else:out[-1].append(t)
 return tuple(map(tuple,out))
def join(z,d):
 if z is None:return None
 if d is None:return z
 y=[]
 for i,v in enumerate(z):
  if i:y.append(d)
  y.extend(v)
 return tuple(y)
def encode(model):
 d,M=model;w=wire_model(M)
 return b'LOC1'+(b'\0'if d is None else b'\1'+encstr(d))+w
def decode(model,x):
 d,M=model;return join(decode_model(M,x),d)
def read(data):
 from affine_address_template import readstr
 if data[:4]!=b'LOC1':raise ValueError('magic')
 if data[4]==0:d=None;i=5
 elif data[4]==1:d,i=readstr(data,5)
 else:raise ValueError('chart tag')
 return d,read_model(data[i:])
def fit(pairs,seconds):
 P=tuple((tuple(x),tuple(y))for x,y in pairs)
 start=time.perf_counter();end=start+seconds
 from collections import Counter
 C=Counter(t for _,y in P for t in y)
 # Most frequent delimiter first after the literal exact baseline.
 # Ordering affects only anytime search, not eligibility or interpretation.
 menu=[None]+sorted(C,key=lambda d:(-C[d],d))
 best=None;R=[]
 for d in menu:
  elapsed=time.perf_counter()
  if elapsed>=end:break
  Q=[(x,split(y,d))for x,y in P]
  M,r,_=fit_pairs(Q,end-elapsed)
  complete=all(len(x)in M for x,_ in Q)
  v=None
  if complete:
   model=d,M;b=encode(model);v=len(b)
   z=(v,b,model)
   if best is None or z[:2]<best[:2]:best=z
  R.append(dict(delimiter=d,complete=complete,all_individual_min=all(z['exact_optimal']for z in r.values()),wire=v,groups=len(M),nodes=sum(z['nodes']for z in r.values())))
 if best is None:return None,dict(results=R,menu_complete=len(R)==len(menu))
 G=read(best[1]);assert encode(G)==best[1]and all(decode(G,x)==y for x,y in P)
 return G,dict(results=R,menu_complete=len(R)==len(menu),wire=best[0],selected=G[0],seconds=time.perf_counter()-start)
def control():
 from itertools import product
 n=6
 def target(x):return tuple(w for bit in x for w in (('a','#')if bit=='1'else('#',)))
 X=list(product('01',repeat=n));P=[(x,target(x))for x in X]
 G,r=fit(P,30)
 # Certificate: absolute output coordinate n changes when any one input bit
 # toggles from all zero, so every deterministic support includes all n bits.
 z=('0',)*n;assert len(target(z))==n
 for i in range(n):
  x=z[:i]+('1',)+z[i+1:];assert len(target(x))==n+1
 assert G[0]=='#'
 return dict(n=n,cube=len(P),absolute_stop_coordinate_requires_all_n=True,report=r)
if __name__=='__main__':
 import json;print(json.dumps(control()))
