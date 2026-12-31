"""Exact consumer-specific mixed byte argmax and causal update.
Positive base/point/span law. Certified type-level support prunes bytes;
unknown support always uses all 256. No learned weight/raw law changes."""
import collections,hashlib,importlib,math,sys,time,json,resource
from fractions import Fraction as F
from pathlib import Path
from physical_context import corp,sha
from physical_stream import jclass,mclass,numeric_factor_sha
DEN=1<<64
PINS={
'joint_invocation_deploy':'8bd0d839749e2fb257f3bfd8303e2f2cf75b91f219a28e89d4872c18163564ef',
'alllearned_native_deploy':'10e4aa9605a26a94b0bf02b05cadfa595799bf1610d084a25a053326920fcbc7',
'invocation_shape2':'8b622b56596222cfc3edf9e9f58d759b3c4c223aeb13417f963334695ac0fb58',
'learned_native_fst':'d4bb3fd914fe3e641b9b85e3172a35c4b1dbd93458494087aada96d7c964732d',
'learned_composition':'27b179df951e20d90ff55c7c29a43c34e8aa29d01148d9091faf13c9a3a5a1ff',
'learned_composition_int':'1fcad32c175d6039c863c383f622f1641fe0d65720bade05b42aae3f142e534c',
'joint_native':'07b45eff541b87bbd6dd5c803e6c4ed4b6e636c6e6854802e941004041d2bfcc',
'native_affine':'018bf8805908d3929abdecf2797a264ab248b6992efdd5cdb7e88d49c722f681',
}
def certified_support(P,kind):
 """Source-ABI support proof, not observed zeroes. NFTR and composition
 emit AI bytes and marker. JNV copy/shape concatenates numeric LEX and
 resident literal bytes. Unknown code => None."""
 if P is None:return set()
 required={'learned_native_fst','learned_composition','learned_composition_int'}
 required|=({'joint_invocation_deploy','invocation_shape2','joint_native'} if kind=='JCG' else {'alllearned_native_deploy','native_affine'})
 try:
  for k in required:
   m=importlib.import_module(k)
   if sha(Path(m.__file__).read_bytes())!=PINS[k]:return None
  from learned_native_fst import Native,AI
  M=P.M;expected=importlib.import_module('joint_invocation_deploy' if kind=='JCG' else 'alllearned_native_deploy').Model
  if type(M) is not expected:return None
  z={y for y in AI if 0<=y<256}
  for N in (M.F,M.G):
   if N is not None:
    if type(N) is not Native:return None
    z.add(N.marker)
  if kind=='JCG' and M.tree is not None:
   z.update(M.bound)
   for g in M.S:
    for s in g:z.update(s)
  assert z<=set(range(256));return z
 except (AttributeError,ImportError,OSError,TypeError):return None
def dyadic(f):
 d=f.denominator
 return d>0 and not (d&(d-1))
def floorceil(n,d,b):
 assert 0<=n<=d and d>0
 q,r=divmod(n<<b,d)
 return q,q+bool(r)
def termsum(P):return sum((F(n,d)for n,d in P),F(0))
def resolve(nums,a,points,T,support,stat=None,word_bits=64):
 """nums exact positive integer normalized /2^64; a,points and span masses
 nonnegative. T entries (w, pure prefix-cylinder f, marker, prefix, q).
 support is certified union of span output byte support, or None.
 Return tie-lowest exact winner, exact total mass and cached native prefix
 values in T order for same causal state transition."""
 s=stat if stat is not None else collections.Counter()
 assert len(nums)==256 and a>=0
 best=max(range(256),key=lambda y:nums[y])
 if not points and not T:
  s['base_only_steps']+=1;s['candidates']+=1
  if not a:best=0
  return best,a*F(nums[best],DEN),()
 C={best}|set(points)
 if T:
  if support is None:C=set(range(256));s['fallback_all_byte_steps']+=1
  else:C|=support;s['certified_support_steps']+=1
 if not a:C.add(0)
 C=sorted(C);s['candidates']+=len(C);s['max_candidates']=max(s['max_candidates'],len(C));s['max_active_spans']=max(s['max_active_spans'],len(T))
 if not T and dyadic(a) and all(dyadic(d)for d in points.values()):
  s['dyadic_steps']+=1
  e=64+a.denominator.bit_length()-1
  m=max([e]+[f.denominator.bit_length()-1 for f in points.values()])
  s['max_dyadic_den_exp']=max(s['max_dyadic_den_exp'],m)
  def ticket(y):
   f=points.get(y,F(0))
   return (a.numerator*nums[y]<<(m-e))+(f.numerator<<(m-(f.denominator.bit_length()-1)))
  y=max(C,key=ticket);n=ticket(y);s['max_dyadic_num_bits']=max(s['max_dyadic_num_bits'],n.bit_length())
  return y,F(n,1<<m),()
 # Positive-sum outward ledger: each term≤1, m*2^b≤2^(word_bits−1)
 # for m within supported word range; Python integer fallback otherwise.
 m=2+len(T);b=max(0,word_bits-1-(m-1).bit_length())
 s['interval_steps']+=1;s['min_interval_bits']=min(s.get('min_interval_bits',b),b)
 R=[];zs={};pairs={}
 for y in C:
  P=[];Z=[]
  if a:P.append((a.numerator*nums[y],a.denominator*DEN))
  d=points.get(y,F(0))
  if d:P.append((d.numerator,d.denominator))
  for w,f,end,p,q in T:
   if support is not None and y not in support:z=F(0)
   else:
    z=F(f(p+bytes([y])));s['native_prefix_calls']+=1
    assert 0<=z<=q
   Z.append(z)
   if z and w:P.append((w.numerator*z.numerator*q.denominator,w.denominator*z.denominator*q.numerator))
  lo=hi=0
  for n,d in P:
   s['max_rational_nbits']=max(s['max_rational_nbits'],n.bit_length())
   s['max_rational_dbits']=max(s['max_rational_dbits'],d.bit_length())
   l,h=floorceil(n,d,b);lo+=l;hi+=h
  R.append((y,lo,hi));zs[y]=tuple(Z);pairs[y]=P
 ystar,L,_=max(R,key=lambda x:(x[1],-x[0]))
 V=[y for y,l,h in R if h>L or h==L and y<=ystar]
 assert ystar in V and V
 s['interval_survivors']+=len(V);s['max_interval_survivors']=max(s['max_interval_survivors'],len(V))
 if len(V)>1:
  s['exact_fallback_steps']+=1;s['exact_fallback_candidates']+=len(V)
  q,y=max((termsum(pairs[y]),-y)for y in V);y=-y
 else:y=V[0];q=termsum(pairs[y])
 return y,q,zs[y]
def j_sparse(J,D,mode):
 C=jclass(J,D,mode)
 class Sparse(C):
  def __init__(self,cp,root):
   super().__init__(cp,root);self.support=certified_support(self.P,'JCG');self.work=collections.Counter()
  def greedy(self):
   a,T=self.starts();nums=self.B.vector();y,v,Z=resolve(nums,a,{},T,self.support,self.work)
   bound=a*F(nums[y],DEN);new=[]
   for (w,f,d,p,q),z in zip(T,Z):
    if not z:continue
    x=p+bytes([y]);t=w*z/q
    if x.endswith(d):bound+=t
    else:new.append((t,f,d,x,z))
   n=bound+sum((w for w,*_ in new),F(0));assert n==v and n>0
   self.bound=bound/n;self.open=[(w/n,*x)for w,*x in new];self.raw.append(y);self.B.observe(y);self.startcache=None;return y,n
 return Sparse
def m_sparse(N,D,mode):
 C=mclass(N,D,mode)
 class Sparse(C):
  def __init__(self,cp,root):
   super().__init__(cp,root);self.support=certified_support(self.P,'MCG');self.work=collections.Counter()
  def greedy(self):
   a,T=self.starts();c,d,_,_=self.P.local() if self.P else(F(1),{},0,0)
   points={y:a*v for y,v in d.items()if a*v};a*=c
   nums=self.B.vector();y,v,Z=resolve(nums,a,points,T,self.support,self.work)
   bound=a*F(nums[y],DEN)+points.get(y,F(0));new=[]
   for (w,f,d,x,q),z in zip(T,Z):
    if not z:continue
    x=x+bytes([y]);m=w*z/q
    if x.endswith(d):bound+=m
    else:new.append((m,f,d,x,z))
   n=bound+sum((w for w,*_ in new),F(0));assert n==v and n>0
   self.boundary=bound/n;self.open=[(w/n,*x)for w,*x in new];self.B.observe(y);self.raw.append(y);self.cache=None
   if self.P and self.P.M.TO:self.P.M.TO.observe(y)
   return y,n
 return Sparse
def control():
 B=[1<<56]*256;cases=0;counts=collections.Counter()
 def atom(d):
  assert sum(d.values(),F(0))==1
  return lambda p:d.get(p[0],F(0))if len(p)==1 else F(0)
 for w in (F(1,2),F(1,3),F(1,1<<100)):
  for keys in ((0,1),(77,255),(0,8,100),(255,)):
   p={y:F(1,len(keys))for y in keys};T=[(w,atom(p),b'!',b'',F(1))]
   a=1-w;full=[a*F(n,DEN)+w*p.get(y,F(0))for y,n in enumerate(B)]
   gold=max(range(256),key=lambda y:full[y]);assert sum(full)==1
   for S in (set(keys),None):
    y,z,Z=resolve(B,a,{},T,S,counts);assert y==gold and z==full[y] and Z==(p.get(y,F(0)),);cases+=1
 for w in (F(1,2),F(1,3),F(1,1<<100)):
  for y0 in (0,255):
   points={y0:w};full=[(1-w)*F(n,DEN)+points.get(y,F(0))for y,n in enumerate(B)];a=1-w
   y,z,Z=resolve(B,a,points,[],set(),counts);assert y==max(range(256),key=lambda y:full[y]) and z==full[y];cases+=1
 B=[1<<56]*256;B[0]-=1;B[254]+=1
 p={0:F(1,2),2:F(1,2)};r={2:F(1,2),254:F(1,2)}
 T=[(F(1,7),atom(p),b'!',b'',F(1)),(F(2,7),atom(r),b'!',b'',F(1))]
 pts={255:F(1,7)};a=F(3,7)
 full=[a*F(n,DEN)+pts.get(y,F(0))+F(1,7)*p.get(y,F(0))+F(2,7)*r.get(y,F(0))for y,n in enumerate(B)]
 assert sum(full)==1
 for S in (set(p)|set(r),None):
  y,z,Z=resolve(B,a,pts,T,S,counts);assert y==max(range(256),key=lambda y:full[y]) and z==full[y];cases+=1
 return dict(cases=cases,work=dict(counts),all_exact=True)
def benchmark(name,mode,prior):
 p,b,raw,pos=corp(name);sys.path.insert(0,str(p));ROOT=Path('.');cp=(p/'joint.bin').read_bytes();st=time.perf_counter()
 if name=='JCG':
  import joint_native as J,joint_decode as D
  _,v=J.unpack(cp);P=J.Offers(v,ROOT)
  for d in J.load_train(p):
   g,s=P.graph(d)
   if g[1]:a,e,*_=g[1][0];prefix=d[:a];break
  C=j_sparse(J,D,mode)
 else:
  import native_affine as N,affine_decode as D
  _,v=N.unpack(cp);P=N.Native(v,ROOT)
  for d in N.J.load_train(p):
   g,s=P.compile(d);a=[p for p,_,z in g[0]if z>0]
   if a:prefix=d[:a[0]];break
  C=m_sparse(N,D,mode)
 choose_sec=time.perf_counter()-st
 old=next(z for z in prior if z['name']==name)
 assert sha(cp)==old['cp_sha'] and sha(prefix)==old['prefix_sha']
 horizon=old['output_bytes'];st=time.perf_counter();M=C(cp,ROOT);setup=time.perf_counter()-st
 st=time.perf_counter();Q=[M.observe(y)for y in prefix];prefill=time.perf_counter()-st
 st=time.perf_counter();out=[]
 for i in range(horizon):
  y,n=M.greedy();Q.append(n);out.append(y)
 wall=time.perf_counter()-st
 st=time.perf_counter();prob=numeric_factor_sha(Q).hex();outsha=sha(bytes(out));verify=time.perf_counter()-st
 for arm in old['arms']:
  assert prob==arm['prefix_prob_sha'] and outsha==arm['output_sha']
 stats=M.B.stats();M.B.close()
 print(json.dumps(dict(name=name,mode=mode,cp_sha=sha(cp),prefix_sha=sha(prefix),prefix_bytes=len(prefix),output_bytes=horizon,
  support=list(sorted(M.support))if M.support is not None else None,selection_sec=choose_sec,setup=setup,prefill=prefill,generate=wall,verify_sec=verify,
  probability_sha=prob,output_sha=outsha,previous_arms=[{k:a[k]for k in ('label','setup','prefill','generate','verify_sec')}for a in old['arms']],
  work=dict(M.work),stats=stats,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='control':print(json.dumps(control()))
 else:benchmark(sys.argv[1],int(sys.argv[2]),[json.loads(l)for l in open(sys.argv[3])])
