"""Universal error-reserve estimator for any raw-byte predictor with causally determined state.
Two-part guard: half code probability for the original law, half for the coding integral over
all constant mixtures of that law with a uniform proper base. Symbol ranks are unaffected.
"""
import math
import numpy as np
class Guard:
 def __init__(self):
  self.w=np.ones(1);self.logp=0.;self.logs=0.;self.logq=0.;self.n=0;self.rows=0;self.peak=1
 def weights(self):
  t=self.n;k=np.arange(t+1,dtype=float)
  h=(k+1)/(t+2);a=float(self.w@h)
  # Slab-vs-original posterior from exact same prefix; start at symmetric code (1 bit each).
  u=math.exp(self.logs-float(np.logaddexp(self.logs,self.logp)))
  return a,u*a,h
 def observe(self,p,b):
  if not 0<p<=1 or not 0<b<=1:raise ValueError('positive proper realized probabilities required')
  a,g,h=self.weights();s=(1-a)*p+a*b;q=(1-g)*p+g*b
  old=self.w;v=np.zeros(self.n+2);v[:-1]=old*((1-h)*p);v[1:]+=old*h*b
  self.w=v/v.sum();self.logp+=math.log(p);self.logs+=math.log(s);self.logq+=math.log(q);self.n+=1;self.rows+=len(old);self.peak=len(v)
  return q,s,g
 def greedy(self,base_argmax):
  # For a uniform base b=1/A the mode is the original one, even conditional on a scoped
  # learned reserve. If a caller only wants greedy tokens, use base_argmax directly and
  # do not run any posterior update. This specific shortcut does NOT apply to nonuniform b.
  return base_argmax()
def hindsight(ps,uniform):
 ps=np.asarray(ps);d=uniform-ps
 lo=0.;hi=1.
 for _ in range(55):
  m=(lo+hi)/2
  if m==lo or m==hi:break
  if (d/(ps+m*d)).sum()>0:lo=m
  else:hi=m
 a=(lo+hi)/2
 return a,float(np.log((1-a)*ps+a*uniform).sum())
def score_doc(ps,alphabet=256,groups=None):
 n=len(ps);b=1/alphabet;gs={};sp=0.;dp=0.;fixed=0.;raw=0.;rows=0.;history={}
 for i,p in enumerate(ps):
  k=0 if groups is None else groups[i]
  if k not in gs:gs[k]=Guard();history[k]=[]
  r,s,g=gs[k].observe(p,b);history[k].append(p);sp+=math.log(r);dp+=math.log(s);raw+=math.log(p);fixed+=math.log((1-1/256)*p+b/256)
 best=0.;bd=0.;freq=0.
 for k,state in gs.items():
  a,z=hindsight(history[k],b);best+=z;freq+=a*len(history[k])
  bd+=math.log(2*(len(history[k])+1));rows+=state.rows
 return dict(native=raw,fixed=fixed,spike=sp,slab=dp,hindsight=best,alpha_star_weighted_sum=freq,nd=n,work=rows,n_scopes=len(gs),spike_regret=raw-sp,hindsight_regret=best-sp,hindsight_bound=bd,peak_cells=sum(z.peak for z in gs.values()))
