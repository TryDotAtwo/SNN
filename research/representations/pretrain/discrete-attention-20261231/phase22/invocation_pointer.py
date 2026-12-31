"""Conditionally normalized latent pointer sequence, exact marginalized alignment.
Transition is rank-one recency plus adjacent ordered shifts.
"""
import math,json,time
from collections import defaultdict,Counter
import numpy as np
def rec(N,q):
 r=np.exp(np.arange(N,dtype=float)*math.log(q/256));return r/r.sum()
def fwd(a,r,g,h):
 # prior pointer index 0 newest; invalid shift falls back normalized r.
 u=g/256;v=h/256;w=(1-u)*v;z=(1-u)*(1-v)
 c=z*a.sum()+u*a[0]+w*a[-1]
 b=c*r
 if len(a)>1:b[:-1]+=u*a[1:];b[1:]+=w*a[:-1]
 return b
def back(v,r,g,h):
 u=g/256;w=(1-u)*h/256;z=(1-u)*(1-h/256);m=float(r@v)
 b=np.full(len(v),z*m);b[0]+=u*m;b[-1]+=w*m
 if len(v)>1:b[1:]+=u*v[:-1];b[:-1]+=w*v[1:]
 return b
def likelihood(masks,q,g,h,stats=False):
 N=len(masks[0]);r=rec(N,q);A=[];sc=[];a=r*masks[0];s=a.sum()
 if s<=0:return (-math.inf,None)
 a/=s;A.append(a);sc.append(s)
 for m in masks[1:]:
  a=fwd(a,r,g,h)*m;s=a.sum()
  if s<=0:return (-math.inf,None)
  a/=s;A.append(a);sc.append(s)
 log=math.fsum(math.log(v) for v in sc)
 if not stats:return log,None
 B=[None]*len(A);B[-1]=np.ones(N)
 for i in range(len(A)-2,-1,-1):B[i]=back(masks[i+1]*B[i+1]/sc[i+1],r,g,h)
 init=A[0]*B[0];rank=float(init@np.arange(N));mass=float(init.sum());G=H=Z=0.
 u=g/256;v=(1-u)*h/256;w=(1-u)*(1-h/256)
 for i,a in enumerate(A[:-1]):
  y=masks[i+1]*B[i+1]/sc[i+1];m=float(r@y)
  a0=u*(float(a[1:]@y[:-1])+a[0]*m)
  b0=v*(float(a[:-1]@y[1:])+a[-1]*m)
  z0=w*float(a.sum())*m
  G+=a0;H+=b0;Z+=z0
  c=w*float(a.sum())+u*a[0]+v*a[-1];x=c*r*y;mass+=float(x.sum());rank+=float(x@np.arange(N))
 return log,(G,H,Z,mass,rank)
def bfit(s,f):
 if s+f==0:return 0
 x=256*s/(s+f)
 cs={min(255,max(0,math.floor(x))),min(255,max(0,math.ceil(x)))}
 def v(i):
  if i==0:return -math.inf if s else 0.
  return s*math.log(i/256)+f*math.log1p(-i/256)
 return max(cs,key=v)
def qfit(ns,rank):
 a=np.array(list(ns),float);b=np.array([ns[int(n)] for n in a],float);out=[]
 for k in range(1,257):
  if k==256:z=np.log(a);v=-float(b@z)
  else:
   l=math.log(k/256);z=np.log(-np.expm1(a*l))-math.log(-math.expm1(l));v=rank*l-float(b@z)
  out.append(v)
 return int(np.argmax(out))+1
def fit(data,adjoint):
 k=(256,128,128) if adjoint else (256,0,0);seen=set();trace=[];t=time.perf_counter()
 while k not in seen:
  seen.add(k);n=defaultdict(float);G=H=Z=rank=ll=0.
  for m in data:
   x,s=likelihood(m,*k,True);assert s is not None
   a,b,c,d,e=s;G+=a;H+=b;Z+=c;n[len(m[0])]+=d;rank+=e;ll+=x
  trace.append(dict(k=k,ll=ll,sec=time.perf_counter()-t))
  new=(qfit(n,rank),bfit(G,H+Z),bfit(H,Z)) if adjoint else (qfit(n,rank),0,0)
  print('pointer',adjoint,trace[-1],flush=True)
  if new==k:break
  k=new
 return max(trace,key=lambda z:z['ll']),trace
def masks(h,w):
 h=list(reversed(h));return [np.asarray([x==y for x in h],dtype=float) for y in w]
