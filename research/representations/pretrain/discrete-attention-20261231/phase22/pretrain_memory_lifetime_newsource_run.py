"""Preregistered fixed physical-memory diagnostic on raw EPUB spine. No fitting or corpus-specific gates.
Common base updated once; every arm independently advances the literal deployed parser with own store.
Census/reference and offline frontier NEVER pass their source values, payoffs or states to causal arms.
"""
import math,random,time,hashlib,json
from fractions import Fraction as F
from tz_base import Base
from tz_offers import Sources
from life_slab import Slab
from lifeonline import Bandit
NAMES=('off','renew','ticket','lock','reservoir')
M=65536
def cdf_y(raw,lex,y):
 c,f=lex
 if f:raw=[(1-f)*v+f*(i==c) for i,v in enumerate(raw)]
 z=math.fsum(raw);q=[1+math.floor((M-256)*v/z) for v in raw];remaining=M-sum(q)
 if not 0<=remaining<=256:raise ArithmeticError('frequency floor')
 q[max(range(256),key=raw.__getitem__)]+=remaining
 return q[y]
def lr(native,y,freq):
 c,j=native
 if c is None:return F(1)
 j=round(256*j)
 if c!=y:return F(256-j,256)
 return F((256-j)*freq+j*M,256*freq)
def ln(f):
 if f==1:return 0.
 # One natural-scale ratio is normally small; fall back to log integers if enormous/tiny.
 try:v=float(f)
 except OverflowError:v=math.inf
 return math.log(v) if 0<v<math.inf else math.log(f.numerator)-math.log(f.denominator)
class Ref(dict):
 def __init__(self,native):
  self.birth={};self.vers=[];self.best=F(1);self.n=0;self.eligible_writes=0;self.oversized=0
  self.max_keys=0;self.peak_payload=0;self.payload=0;self.raw=[]
 def __setitem__(self,k,x):
  if k in self:self.payload-=len(self[k])
  else:self.payload+=len(k[0])
  super().__setitem__(k,x);self.payload+=len(x);self.max_keys=max(self.max_keys,len(self));self.peak_payload=max(self.peak_payload,self.payload)
  ok=max(len(k[0]),len(x))<=160
  self.oversized+=not ok;self.eligible_writes+=ok
  self.birth[k]=self.n;self.n+=1;self.vers.append([self.best,F(1),F(1),ok])
 def read(self,birth,r):
  # Disjoint prefix rewards for one born version. No repeated gain from switching away/back.
  if birth is None or not self.vers[birth][3]:return
  row=self.vers[birth];row[1]*=r;row[2]=max(row[2],row[1]);self.best=max(self.best,row[0]*row[1])
  self.raw.append((r,self.eligible_writes))
def run(w,docs):
 if hashlib.sha256(w).hexdigest()!='238382b9686e1627edbddbae6c40a494c2f373a08f8c40eec743aabd8d330254':raise ValueError('freeze')
 seed=int.from_bytes(hashlib.sha256(w).digest(),'big');N=max(map(len,docs));band=Bandit(len(NAMES),len(docs),-N*math.log(M),N*math.log(256),random.Random(seed))
 rows=[];start=time.monotonic()
 for i,d in enumerate(docs):
  idx=band.choose();policies=NAMES+(NAMES[idx],)
  # Independent deployment for selected arm uses its own store. For randomized comparator reuse the
  # (independent-per-document) seed of the corresponding published comparator for common random numbers.
  ss=[Sources(w) for _ in policies];base=Base();s=Sources(w);s.obj=R=Ref(s.ns)
  for p,z in zip(policies,ss):z.obj=Slab(p,z.ns,random.Random(seed+1+i))
  sums=[[] for _ in policies];ht=[];uc=[];beg=None;r=F(1);qcount=0;cases=0;offers=matches=0;vecs=0
  for y in d:
   lex,native=s.offers();nat=[]
   for z in ss:
    l,a=z.offers()
    if l!=lex or (a[0] is not None and a!=native):raise AssertionError('causal subset')
    nat.append(a)
   # A matched actual donor requires the common lexical cdf value; a missed donor has constant ratio.
   # Off-equivalent bytes cancel between all laws, so do NOT materialize an unnecessary dense vector.
   need=native[0]==y
   freq=cdf_y(base.vec(),lex,y) if need else None;vecs+=need
   rr=lr(native,y,freq);offers+=native[0] is not None;matches+=need
   r*=rr
   if rr!=1:uc.append(ln(rr))
   for j,(z,a) in enumerate(zip(ss,nat)):
    # On physical misses no counterfactual native reward enters ANY policy or estimate.
    if a[0] is not None:
     g=ln(lr(a,y,freq));sums[j].append(g)
     if j==4:ht.append(g*z.obj.n)
   switch=s.kind is None or (y in s.S)!=s.kind
   if switch:
    if beg is not None:R.read(beg,r);qcount+=1;cases+=r!=1
    beg=None;r=F(1)
   base.step(y);s.observe(y)
   for z in ss:z.observe(y)
   if switch and s.o is not None:beg=R.birth[(s.h,s.role)]
  if beg is not None:R.read(beg,r);qcount+=1;cases+=r!=1
  g=[math.fsum(v) for v in sums];band.update_cost(-g[-1])
  if abs(g[idx]-g[-1])>1e-10:raise AssertionError('paired random route')
  opt=ln(R.best);un=math.fsum(ln(v[2]) for v in R.vers if v[3])
  keep=math.fsum(ln(v[1]) for v in R.vers if v[3])
  if max(g[:-1])>opt+1e-8 or opt>un+1e-8:raise AssertionError('offline bound')
  rows.append(dict(bytes=len(d),births=R.n,eligible=R.eligible_writes,oversize=R.oversized,read_runs=qcount,nonneutral_read_runs=cases,offered_bytes=offers,matched_bytes=matches,dense_cdfs=vecs,full_table_peak_keys=R.max_keys,peak_counted_key_payload_bytes=R.peak_payload,common_base_sam_states=len(base.sam.k),highest_run_capture=s.max_cap,policy_nats=dict(zip(NAMES,g[:5])),one_slot_offline_nats=opt,unbounded_offline_nats=un,eligible_keepall_nats=keep,uncapped_keepall_nats=math.fsum(uc),bandit_arm=NAMES[idx],bandit_gain_nats=g[-1],ht_est_nats=math.fsum(ht),ht_sd_upper=math.fsum(abs(ln(t))*math.sqrt(n-1) for t,n in R.raw),ht_sample_nontrivial_byte_rewards=len(ht)))
 return dict(abi='K1-324B+shared',physical_record_bytes=324,trained_weight_bytes=len(w),common_published_upper_episode_bytes=N,exp3_regret_bound_nats=band.bound(),wall_seconds=time.monotonic()-start,rows=rows)

if __name__=='__main__':
 import argparse
 from life_source import fetch
 ap=argparse.ArgumentParser();ap.add_argument('to1_weights_json');args=ap.parse_args()
 w=bytes.fromhex(json.load(open(args.to1_weights_json))['key']);docs,manifest=fetch()
 if manifest['zip_sha256']!='8920c32185106b53e7a87c101b7908193ce1ad00048ee77e0aa60f2fa2dbf4ae':raise SystemExit('Publisher artifact changed: do not treat this as the registered panel or refit.')
 print(json.dumps(dict(source=manifest,result=run(w,docs)),separators=(',',':')))
