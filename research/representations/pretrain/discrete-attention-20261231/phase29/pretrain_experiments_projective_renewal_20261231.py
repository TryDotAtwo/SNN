"""Exact projective integer streaming renewal gauge. Same raw mixture law.
Boundary/open branch coefficients share a common gauge; no per-branch q
division or normalized posterior state. Integer common-denominator/GCD
canonicalization only after the actual observed byte."""
import collections,math,sys,time,json,resource
from pathlib import Path
from fractions import Fraction as F
from physical_context import corp,sha
from physical_stream import StreamBase,numeric_factor_sha
from sparse_greedy import certified_support,resolve
from reverse_provider import Manager,install
DEN=1<<64
class Kernel:
 def __init__(self,base,starts,local,source_observe,support):
  self.base=base;self.starts_fn=starts;self.local_fn=local;self.source_observe=source_observe;self.support=support
  self.raw=bytearray();self.B=1;self.open=[];self.Z=F(1);self.work=collections.Counter();self.gauge=collections.Counter()
 def split(self):
  r,A=self.starts_fn(bytes(self.raw));assert r>=0 and r+sum(g for j,g,f,d in A)==1
  ordinary=F(self.B)*r
  T=self.open+[(F(self.B)*g,f,d,b'',F(1))for j,g,f,d in A if g]
  S=self.B+sum(c for c,*_ in self.open)
  assert S>0
  a,d=self.local_fn();assert a>=0 and a+sum(d.values(),F(0))==1
  self.gauge['start_count']+=len(A);self.gauge['max_active'] = max(self.gauge['max_active'],len(T))
  return ordinary*a,{y:ordinary*p for y,p in d.items()if ordinary*p},T,S
 def native_values(self,T,y):
  z=[]
  for c,f,d,p,q in T:
   u=F(0) if self.support is not None and y not in self.support else F(f(p+bytes([y])))
   assert 0<=u<=q;z.append(u)
  return tuple(z)
 def observed_mass(self,n,a,d,T,y,z):
  return a*F(n,DEN)+d.get(y,F(0))+sum(c*u for (c,*_),u in zip(T,z))
 def vector(self):
  a,d,T,S=self.split();n=self.base.vector()
  V=[self.observed_mass(n[y],a,d,T,y,self.native_values(T,y))/self.Z for y in range(256)]
  assert min(V)>0 and sum(V,F(0))==1
  return V
 def commit(self,y,n,a,d,T,z,selected=None):
  B=a*F(n,DEN)+d.get(y,F(0));new=[]
  for (c,f,end,p,q),u in zip(T,z):
   assert 0<=u<=q
   if not u:self.gauge['mismatch_drops']+=1;continue
   x=p+bytes([y])
   if x.endswith(end):B+=c*u;self.gauge['completion_count']+=1
   else:new.append((F(c),f,end,x,u))
  U=B+sum(c*q for c,f,end,x,q in new)
  assert U>0 and (selected is None or U==selected)
  prob=U/self.Z;assert 0<prob<=1
  self.gauge['max_cond_num_bits']=max(self.gauge['max_cond_num_bits'],prob.numerator.bit_length());self.gauge['max_cond_den_bits']=max(self.gauge['max_cond_den_bits'],prob.denominator.bit_length())
  if not new:
   assert B==U
   self.B=1;self.open=[];self.Z=F(1);self.gauge['exact_empty_resets']+=1
  else:
   v=[B]+[a[0]for a in new]
   D=math.lcm(*(x.denominator for x in v));I=[x.numerator*(D//x.denominator)for x in v];g=math.gcd(*I)
   assert g>0;I=[x//g for x in I]
   self.B=I[0];self.open=[(c,*a[1:])for c,a in zip(I[1:],new)];self.Z=U*F(D,g)
   assert self.Z==self.B+sum(c*q for c,f,d,x,q in self.open) and math.gcd(*I)==1
   self.gauge['integer_gauge_rescales']+=1
   self.gauge['max_coefficient_bits']=max(self.gauge['max_coefficient_bits'],max(c.bit_length()for c in I))
   self.gauge['max_rescale_denom_bits']=max(self.gauge['max_rescale_denom_bits'],D.bit_length())
   self.gauge['max_projective_mass_num_bits']=max(self.gauge['max_projective_mass_num_bits'],self.Z.numerator.bit_length())
   self.gauge['max_projective_mass_den_bits']=max(self.gauge['max_projective_mass_den_bits'],self.Z.denominator.bit_length())
  self.raw.append(y);self.base.observe(y);self.source_observe(y);return prob
 def observe(self,y):
  a,d,T,S=self.split();n=self.base.num(y);z=self.native_values(T,y)
  return self.commit(y,n,a,d,T,z)
 def greedy(self):
  a,d,T,S=self.split();n=self.base.vector()
  # Positive rank scale only, not a normalized posterior or actual raw mass.
  # Individual coefficient terms bounded by S; pseudo prefix denominator 1.
  V=[(F(c,S),f,end,p,F(1))for c,f,end,p,q in T]
  y,q,z=resolve(n,a/S,{v:p/S for v,p in d.items()},V,self.support,self.work)
  return y,self.commit(y,n[y],a,d,T,z,q*S)
def controls():
 # Independent exact raw-prefix likelihood by enumerating all native atom
 # events from a boundary. Native starts at multiple positions; spans can
 # overlap in the alternative path DAG and end censored.
 atoms={b'ab!':F(1,2),b'a!':F(1,3),b'bb!':F(1,6)}
 def f(p):return sum((q for x,q in atoms.items()if x.startswith(p)),F(0))
 def gate(h):return F(1,2)if len(h)%2==0 else F(1,3)
 def starts(h):g=gate(h);return 1-g,[(0,g,f,b'!')]
 a=F(3,4);d={ord('a'):F(1,4)}
 class Base:
  def num(self,y):return 1<<56
  def vector(self):return [1<<56]*256
  def observe(self,y):pass
 def literal(y):return a*F(1,256)+d.get(y,F(0))
 def P(h):
  A=[F(0)]*(len(h)+1);A[0]=F(1);cens=F(0)
  for i,y in enumerate(h):
   g=gate(h[:i]);A[i+1]+=A[i]*(1-g)*literal(y)
   for x,q in atoms.items():
    if h[i:].startswith(x):A[i+len(x)]+=A[i]*g*q
    elif len(h)-i<len(x) and x.startswith(h[i:]):cens+=A[i]*g*q
  return A[-1]+cens
 n=0;allvec=0;G=collections.Counter()
 for h in (b'',b'a',b'ab',b'ab!',b'aa!',b'bb!a',b'Xa',b'!'):
  M=Kernel(Base(),starts,lambda:(a,d),lambda y:None,{y for x in atoms for y in x})
  z=F(1)
  for y in h:z*=M.observe(y);n+=1
  assert z==P(h)
  V=M.vector();assert all(V[y]==P(h+bytes([y]))/P(h)for y in range(256));allvec+=256
  for k,v in M.gauge.items():
   if k.startswith('max_'):G[k]=max(G[k],v)
   else:G[k]+=v
  y,q=M.greedy();assert y==max(range(256),key=lambda y:V[y]) and q==V[y]
 return dict(exact_observed_controls=n,independent_full_raw_cells=allvec,prefixes=8,gauge=dict(G))
def benchmark(name,prior_file,core_file):
 p,b,raw,pos=corp(name);sys.path.insert(0,str(p));ROOT=Path('.');cp=(p/'joint.bin').read_bytes()
 if name=='JCG':
  import joint_native as J
  with open(prior_file) as f:prior=json.load(f)
  b,v=J.unpack(cp);P=J.Offers(v,ROOT);st=time.perf_counter()
  for x in J.load_train(p):
   g,s=P.graph(x)
   if g[1]:a,e,*_=g[1][0];prefix=x[:a];break
 else:
  import native_affine as N
  prior=next(z for z in map(json.loads,open(prior_file))if z['name']=='MCG')
  b,v=N.unpack(cp);P=N.Native(v,ROOT);st=time.perf_counter()
  for x in N.J.load_train(p):
   g,s=P.compile(x);a=[p for p,_,z in g[0]if z>0]
   if a:prefix=x[:a[0]];break
 choose=time.perf_counter()-st;assert sha(prefix)==prior['prefix_sha']and sha(cp)==prior['cp_sha']
 st=time.perf_counter();base=StreamBase(b,1);manager=None
 if name=='JCG':
  P=J.Offers(v,ROOT);support=certified_support(P,name);assert support is not None
  z=[z for z in map(json.loads,open(core_file))if z['name']=='JCG'and 'mode'in z]
  cap=next(z['before']['resident_capacity_bytes']for z in z if z['mode']==0)-next(z['before']['resident_capacity_bytes']for z in z if z['mode']==1)
  manager=Manager(cap);install(P.M,manager)
  M=Kernel(base,P.exact_starts,lambda:(F(1),{}),lambda y:None,support)
 else:
  P=N.Native(v,ROOT);P.M.reset();support=certified_support(P,name)
  def local():
   a,d,_,_=P.local();return a,d
  M=Kernel(base,P.spans,local,lambda y:P.M.TO.observe(y)if P.M.TO else None,support)
 setup=time.perf_counter()-st;st=time.perf_counter();Q=[M.observe(y)for y in prefix];prefill=time.perf_counter()-st
 st=time.perf_counter();out=[]
 # Both previous fixed physical stream runs generated exactly one 256-byte block.
 horizon=256
 for i in range(horizon):y,q=M.greedy();Q.append(q);out.append(y)
 generation=time.perf_counter()-st;st=time.perf_counter();prob=numeric_factor_sha(Q).hex();outsha=sha(bytes(out));verify=time.perf_counter()-st
 assert prob==prior['probability_sha']and outsha==prior['output_sha'];stats=base.stats();base.close()
 print(json.dumps(dict(name=name,cp_sha=sha(cp),prefix_sha=sha(prefix),prefix_bytes=len(prefix),output_bytes=horizon,output_sha=outsha,probability_sha=prob,
  selection_sec=choose,setup=setup,prefill=prefill,generate=generation,verify=verify,prior={k:prior[k]for k in ('setup','prefill','generate')},
  work=dict(M.work),gauge=dict(M.gauge),base=stats,compiled_provider=manager.result()if manager else None,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='control':print(json.dumps(controls()))
 else:benchmark(*sys.argv[1:4])
