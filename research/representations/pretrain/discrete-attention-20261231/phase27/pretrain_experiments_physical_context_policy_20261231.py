"""Resource and evidence conditioned policy for an exact physical model.
No timing is assumed portable. If no defensible profile/bounds for the present
hardware, consumers and future workload are available, use compact fallback.
The caller supplies resource cap (resident compiler-independent model bytes)
and actual remaining work; no invented priors or crossover constants."""
from dataclasses import dataclass
from math import isfinite
from physical_context import Model,sha
@dataclass(frozen=True)
class Layout:
 mode:int
 cp_sha:str
 resource_id:str
 resident_bound:int
 cache_cap:int # 0 for static mode; must equal profiled adaptive hard cap
 setup:tuple # wall seconds for all cold layout compilation/checks
 score_per_byte:tuple
 generate_per_byte:tuple
 def interval(self,score_bytes,generate_bytes):
  assert self.mode in (0,1,2) and self.resident_bound>=0
  a,b=self.setup;c,d=self.score_per_byte;e,f=self.generate_per_byte
  assert all(isfinite(x) and x>=0 for x in(a,b,c,d,e,f)) and a<=b and c<=d and e<=f
  return a+score_bytes*c+generate_bytes*e,b+score_bytes*d+generate_bytes*f
def choose(cp_sha,resource_id,memory_cap,score_bytes,generate_bytes,layouts=()):
 """Minimize worst time under supplied valid conditional interval bounds.
 Bounds are externally justified, conditional on current device/consumer/access
 distribution. Equal endpoints alone are merely empirical point estimates,
 not universal bounds. If no applicable evidence, use compact fallback.
 """
 assert memory_cap>=0 and score_bytes>=0 and generate_bytes>=0
 feasible=[(x.interval(score_bytes,generate_bytes),x)for x in layouts
   if x.cp_sha==cp_sha and x.resource_id==resource_id
   and (memory_cap==0 or max(x.resident_bound,x.cache_cap)<=memory_cap)]
 if not feasible:return dict(mode=1,cap=memory_cap,reason='no applicable time bounds; exact compact fallback, actual cap checked by constructor')
 (lo,hi),p=min(feasible,key=lambda a:(a[0][1],a[1].resident_bound,a[1].mode))
 strict=all(hi<l for (l,h),x in feasible if x is not p)
 return dict(mode=p.mode,cap=p.cache_cap if p.mode==2 else memory_cap,
   reason='strict interval dominance conditional on supplied bounds' if strict else 'minimum supplied upper time, no claim of strict or pointwise dominance',
   interval=[lo,hi],candidates=[dict(mode=x.mode,interval=[l,h],resident_bound=x.resident_bound) for(l,h),x in feasible])
def open_auto(cp,resource_id,memory_cap,score_bytes,generate_bytes,layouts=()):
 decision=choose(sha(cp),resource_id,memory_cap,score_bytes,generate_bytes,layouts)
 return Model(cp,decision['mode'],decision['cap']),decision
def observed_layouts(rows,resource_id):
 """Descriptive same-workload point estimates. NOT confidence bounds for
 unseen data, hardware, process contention or altered operation mixes."""
 out=[]
 for z in rows:
  if 'mode' not in z:continue
  f=z['final'];n=z['N'];assert n>0
  bound=f['adaptive_budget'] if f['mode']==2 else f['resident_capacity_bytes']
  if f['mode']!=z['mode']:continue # fallback is not a successful distinct profile
  out.append(Layout(z['mode'],z['cp_sha'],resource_id,bound,f['adaptive_budget'],(z['create'],)*2,(z['score']/n,)*2,(z['gen']/n,)*2))
 return out
