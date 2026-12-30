"""Actual one-pass alternating optimization of proper shared neural and discrete program likelihood.
CPU. No dev data/model labels passed into train(), no artifact upload required for reproduction.
"""
import collections,hashlib,itertools,json,math,struct,sys,time,base64
import numpy as np
import autograd.numpy as ag
from autograd import value_and_grad
import nnref as nn
import record_fold as rf
import record_fold_deploy as dep
def rows_for(d,o,i):
 out=[];pos=0
 for r,raw,c in rf.rows(d,o,i):out.append((r,raw,c,pos,pos+len(raw)));pos+=len(raw)
 assert pos==len(d);return out
def events(rr,spec):
 o,i,a,ki,v,f=spec;db={};k=len(ki);end=bytes((o,))
 for t in range(len(rr)-1):
  row=rr[t];r=row[0]
  if not row[2]:break
  if len(r)==a:db[tuple(r[j] for j in ki)]=r[v]
  val,depth=rf.read(db,r,f,k)
  if val is None:continue
  rr1=rr[t+1];raw=rr1[1];p=val+end
  yield t+1,int(len(r)==a),p==raw if rr1[2] else p.startswith(raw)
def incidence(docs,seps):
 """Same empirical objective only: retain shortest then earliest wire for equal score signatures.
 Index includes ordered separator roles; no claim of equality of future predictions.
 """
 table={};R={};n=0
 for o,i in itertools.permutations(seps,2):
  D=[rows_for(d,o,i) for d in docs];R[o]=D;ar=sorted({len(r) for rr in D for r,raw,c,_,_ in rr if c and 2<=len(r)<=255});m=max(ar,default=0)
  for a in ar:
   for k in range(1,a):
    for ix in itertools.permutations(range(a),k+1):
     for fold in rf.folds(m,k):
      spec=(o,i,a,ix[:-1],ix[-1],fold);hit=[[],[]];miss=[0,0];off=0
      for rr in D:
       for j,z,mat in events(rr,spec):
        if mat:hit[z].append(off+j)
        else:miss[z]+=1
       off+=len(rr)
      key=(o,tuple(hit[0]),miss[0],tuple(hit[1]),miss[1]);candidate=(len(rf.encode(spec,(0,0))),n,spec)
      if key not in table or candidate[:2]<table[key][:2]:table[key]=candidate
      n+=1
 return R,sorted([(v[1],v[2],k) for k,v in table.items()]),n
def select(docs,ls,R,S):
 L={o:np.array([math.fsum(l[s:e]) for rr,l in zip(D,ls) for _,raw,c,s,e in rr]) for o,D in R.items()}
 best=(0.,b'',None,None,0.);grid=[0.,.25,.5,.75];jcache={}
 for order,spec,(o,hi0,ms0,hi1,ms1) in S:
  rate=[];gain=0.
  for hi,ms in [(hi0,ms0),(hi1,ms1)]:
   key=(o,hi,ms)
   if key not in jcache:
    vals=L[o][list(hi)] if hi else np.empty(0)
    scores=[0.]+[math.fsum(np.logaddexp(math.log1p(-w),math.log(w)-vals))+ms*math.log1p(-w) for w in grid[1:]];j=max(range(len(scores)),key=scores.__getitem__);jcache[key]=(j,scores[j])
   j,s=jcache[key];rate.append(j);gain+=s
  wire=rf.encode(spec,rate);net=gain-8*len(wire)*math.log(2) if any(rate) else 0
  if net>best[0]:best=(net,wire,spec,tuple(rate),gain)
 net,w,spec,gates,gain=best
 return dict(net=net,wire=w.hex(),spec=spec,gates=gates,gain=gain)
def actions(d,p):
 if not p['wire']:return []
 s=p['spec'];rr=rows_for(d,s[0],s[1]);out=[]
 for j,z,hit in events(rr,s):
  if q:=p['gates'][z]:out.append((rr[j][3],rr[j][4],q/4,hit))
 return out
def score(lp,A,xf=np):
 val=xf.sum(lp)
 for s,e,w,hit in A:
  val=val+(xf.logaddexp(math.log1p(-w),math.log(w)-xf.sum(lp[s:e])) if hit else math.log1p(-w))
 return val
def state(c,w,docs,R,S):
 lm=nn.Model(c);q=nn.encode(c,w);c,w=nn.decode(q);lp=[lm.lp(w,d) for d in docs];p=select(docs,lp,R,S);B=math.fsum(math.fsum(l) for l in lp);J=B+p['net'];direct=math.fsum(float(score(l,actions(d,p))) for l,d in zip(lp,docs))-8*len(bytes.fromhex(p['wire']))*math.log(2)
 assert abs(direct-J)<1e-7
 return dict(base_train_nats=B,raw_train_nats=B+p['gain'],penalized_train_nats=J,native=p,wire_sha=hashlib.sha256(q+bytes.fromhex(p['wire'])).hexdigest()),q
def epoch(c,orig,ds,p,seq,joint):
 w=orig.copy().astype(np.float64);v=np.zeros_like(w);h=np.zeros_like(w);a=nn.Model(c,ag);plans=[actions(d,p) if joint else [] for d in ds];mean_len=sum(map(len,ds))/len(ds)
 def loss(z,d,A):
  y=a.canon(d);L=a.forward(z,np.r_[c['v'],y[:-1]])[np.arange(len(y)),y]
  # Every byte in the original TRAIN alphabet; byte-level unknown correction would be constant.
  return -score(L,A,ag)/mean_len  # uniform document sampling, fixed corpus mean equals original 50 for this fit
 grad=value_and_grad(loss)
 for t,k in enumerate(seq,1):
  lv,g=grad(w,ds[k],plans[k]);h=.9*h+.1*g;v=.999*v+.001*g*g;w-=.001*h/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1e-8)
 return w
def test_math():
 def f(x):
  # Full hit, a forced miss, and a no-event background symbol.
  return score(x,[(0,2,.75,True),(2,4,.5,False)],ag)
 x=np.log([.1,.5,.2,.4,.3]);lv,g=value_and_grad(f)(x);bg=.25*.05/(.75+.25*.05)
 ex=np.array([bg,bg,1.,1.,1.]);assert np.allclose(g,ex,atol=1e-12)
 return dict(gradient=g.tolist(),posterior_background_after_complete_hit=bg)
def train(raw,c,w,seps):
 t=time.perf_counter();m=test_math();n=sum(map(len,raw));R,S,struct=incidence(raw,seps);tab=time.perf_counter()-t;t=time.perf_counter();ini,q0=state(c,w,raw,R,S);init_s=time.perf_counter()-t
 seed=int.from_bytes(hashlib.sha256(b'snn-pretrain-standard-causal-reference-v1').digest()[:8],'big')
 rng=np.random.default_rng(seed);nn.init(c,rng);seq=rng.permutation(len(raw));res={};cps={}
 for tag in ('joint','ordinary'):
  t=time.perf_counter();w1=epoch(c,w,raw,ini['native'],seq,joint=(tag=='joint'));train_s=time.perf_counter()-t
  t=time.perf_counter();one,q=state(c,w1,raw,R,S);selection_s=time.perf_counter()-t;accept=one['penalized_train_nats']>ini['penalized_train_nats']
  # Separate diagnostic: original held fixed native p before the second exact native search.
  z=nn.Model(c);_,quant=nn.decode(q);frozen=math.fsum(float(score(z.lp(quant,d),actions(d,ini['native']))) for d in raw)-8*len(bytes.fromhex(ini['native']['wire']))*math.log(2)
  res[tag]=dict(proposed=one,elected='proposed' if accept else 'initial',frozen_native_penalized_train_nats=frozen,gradient_epoch_s=train_s,native_select_and_full_replay_s=selection_s)
  best,b=(one,q) if accept else (ini,q0);cps[tag]=b+bytes.fromhex(best['native']['wire'])
 return dict(initial=ini,arms=res,gradient_check=m,native_structures=struct,train_score_signatures=len(S),train_bytes=n,docs=len(raw),common_incidence_build_time_s=tab,initial_neural_native_search_and_replay_s=init_s),cps
def evaluate(b,groups,cap):
 import neural_fold as hy
 a,wire=hy.split(b);c,w=nn.decode(a);lm=nn.Model(c);_,m=dep.unpack(dep.pack({},wire));p=dict(wire=wire.hex(),spec=m[0] if m else None,gates=m[1] if m else None)
 base=hy.Base(a);n=nb=na=cert=rank=0;L=A=mass=0.
 def value(d):return float(score(lm.lp(w,d),actions(d,p)))
 for g in groups:
  for x in g:
   v=value(x.p);z=[value(x.p+y)-v for y in x.aa];j=x.aa.index(x.y);L+=v+z[j];A+=z[j];mass+=math.exp(z[j]);nb+=len(x.raw);na+=len(x.y);n+=1
   rank+=min(zip(z,x.aa),key=lambda q:(-q[0],q[1]))[1]==x.y
   if m:
    h=hy.Router(m);h.prime(x.p,base) # certificate based only on observed prefix, independently of alternatives; see sibling frozen greedy dev
    cert+=h.target is not None and h.target[h.at:]==x.y and len(x.y)<=cap and h.o not in x.y[:-1] and h.lc>h.lb
 return dict(n=n,full_bpb=-L/nb/math.log(2),answer_bpb=-A/na/math.log(2),correct_closed=rank,greedy_certified_correct_lower_count=cert,mean_unconditional_gold_string_probability=mass/n)
def audit(path):
 import fold_transfer as f
 t=time.perf_counter();q=open(path,'rb').read();c,w=nn.decode(q);train_groups=f.groups('train',2,65536);raw=[x.raw for g in train_groups for x in g];cap=max(len(line) for d in raw for line in d.splitlines(True));report,cps=train(raw,c,w,(10,32));report['stored_checkpoint_b64']={k:base64.b64encode(v).decode() for k,v in cps.items()};report['train_digest']=f.digest(train_groups);report['base_checkpoint_seed_sha']=hashlib.sha256(q).hexdigest();report['eval']={};report['cpu_before_eval_s']=time.perf_counter()-t
 for k,groups in [('used_n2',f.groups('development',2,65536)),('used_n4',f.groups('development',4,65536)),('used_n3_L3',f.fresh_groups(3,65536)),('used_n3_L1',f.fresh_groups(1,65536))]:
  report['eval'][k]={name:evaluate(b,groups,cap) for name,b in cps.items()}
 report['all_wall_s']=time.perf_counter()-t;print(json.dumps(report))
if __name__=='__main__':audit(sys.argv[1])