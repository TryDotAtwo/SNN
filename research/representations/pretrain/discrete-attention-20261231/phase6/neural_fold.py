"""Causal, frozen neural LM plus a portable structured copy operation. NumPy CPU.
No model fit, data-dependent branch lookup, question delimiters or answer options in predictor.
record_fold supplies generic finite-program interpreter only. fold_transfer is used ONLY by evaluator.
"""
import base64,collections,hashlib,json,math,struct,sys,time
import numpy as np
import nnref as nn
import record_fold as rf
import record_fold_deploy as dep
def split(b):
 if b[:4]!=b'TXF1':raise ValueError('invalid magic')
 h=struct.unpack('>I',b[4:8])[0];c=json.loads(b[8:8+h])
 n=8+h+4*sum(math.prod(z[1:]) for z in nn.shapes(c))
 if len(b)<n:raise ValueError('truncated neural weights')
 return b[:n],b[n:]
class Base:
 def __init__(self,chunk):
  self.c,self.w=nn.decode(chunk);self.m=nn.Model(self.c);self.a=np.array(self.c['alphabet']);n=len(self.a)
  self.unseen=np.setdiff1d(np.arange(256),self.a);self.logu=math.log(256-n) if n<256 else 0
 def lp(self,doc):return self.m.lp(self.w,doc) if doc else ()
 def vec(self,p):
  y=self.m.canon(p);v=self.m.forward(self.w,np.r_[self.c['v'],y])[-1];u=np.empty(256);u[self.a]=v[:len(self.a)]
  if len(self.unseen):u[self.unseen]=v[len(self.a)]-self.logu
  return u
def ladder(a,b):return float(np.logaddexp(a,b))
class Router:
 def __init__(self,model):
  self.spec,self.g=model;self.o,self.i,self.a,self.ki,self.v,self.f=self.spec;self.mem={};self.row=bytearray();self.zero()
 def zero(self):self.target=None;self.at=0;self.lc=-math.inf;self.lb=0.
 def boundary(self,r):
  if len(r)==self.a:self.mem[tuple(r[i] for i in self.ki)]=r[self.v]
  s,depth=rf.read(self.mem,r,self.f,len(self.ki));self.zero()
  k=self.g[len(r)==self.a]
  if s is not None and k:
   w=k/4;self.lc=math.log(w);self.lb=math.log1p(-w);self.target=s+bytes((self.o,))
 def parse(self,raw):return tuple(filter(None,raw.split(bytes((self.i,)))))
 def observe(self,x,p):
  u=self.lb+p
  if self.target is not None and self.target[self.at]==x:
   z=ladder(u,self.lc);self.lc-=z;self.lb+=p-z;self.at+=1
   if self.at==len(self.target):self.zero()
  else:z=u;self.zero()
  if x==self.o:self.boundary(self.parse(bytes(self.row)));self.row.clear()
  else:self.row.append(x)
  return z
 def vec(self,z):
  if self.target is None:return z
  a=z+self.lb;x=self.target[self.at];a[x]=ladder(a[x],self.lc);return a
 def prime(self,p,base):
  # Past complete records replace their predecessors' mixture state regardless of prior tokens.
  rr=p.split(bytes((self.o,)))
  for r in rr[:-1]:self.boundary(self.parse(r))
  tail=rr[-1]
  if tail:
   if self.target is None:self.row.extend(tail)
   else:
    raw=base.lp(p)[-len(tail):]
    for x,l in zip(tail,raw):self.observe(x,float(l))
def laws(base,m,doc):
 lp=base.lp(doc);d=Router(m);mix=[d.observe(x,float(p)) for x,p in zip(doc,lp)]
 return lp,mix
def greedy(base,m,p,cap):
 pre=time.perf_counter_ns();r=Router(m) if m is not None else None
 if r is not None:r.prime(p,base)
 dt=time.perf_counter_ns()-pre;pred=bytearray();ns=[];err=0.
 for k in range(cap):
  started=time.perf_counter_ns();z=base.vec(p);y=r.vec(z) if r is not None else z;x=int(np.argmax(y))
  if r is not None:r.observe(x,float(z[x]))
  p+=bytes((x,));pred.append(x);ns.append(time.perf_counter_ns()-started)
  err=max(err,abs(float(np.exp(y).sum())-1))
  if x==10:break
 return bytes(pred),dt,ns,err
def sanity(base,m,p):
 d=Router(m);h=b'';zs=base.lp(p);mx=0.
 for j,x in enumerate(p):
  at=Router(m);at.prime(h,base);z=base.vec(h);u=at.vec(z);v=d.vec(z)
  mx=max(mx,float(np.max(np.abs(u-v))),abs(z[x]-zs[j]),abs(float(np.exp(v).sum())-1))
  q=d.observe(x,float(z[x]));mx=max(mx,abs(q-u[x]));h+=bytes((x,))
 assert mx<1e-10;return mx
def summarize(ds):
 return dict(n=len(ds),mean_us=math.fsum(ds)/len(ds)/1e3,p50_us=float(np.percentile(ds,50))/1e3,p95_us=float(np.percentile(ds,95))/1e3)
def test(base,m,qs,cap):
 a=[dict(n=0,nbytes=0,ansbytes=0,orbits=0,greedy_complete=0,greedy_orbits=0,rank_correct=0,rank_orbits=0,full=0.,ans=0.,bin_ce=0.,pgold=0.,ns=[],pref=[],first=[],err=0.) for j in range(2)]
 for group in qs:
  gok=[0,0];rok=[0,0]
  for e in group:
   targeted=e.aa.index(e.y);v=[[],[]];base_order=(0,1) if a[0]['n']%2==0 else (1,0)
   for option in e.aa:
    doc=e.p+option
    for j,lp in enumerate(laws(base,m,doc)):
     su=math.fsum(lp[len(e.p):]);v[j].append(su)
     if option==e.y:a[j]['full']+=math.fsum(lp);a[j]['ans']+=su
   for j in base_order:
    t=a[j];pred,pt,ns,err=greedy(base,m if j else None,e.p,cap); ok=pred==e.y;gok[j]+=ok
    aa=e.aa;ls=v[j];right=(aa[0] if ls[0]>ls[1] else aa[1] if ls[1]>ls[0] else min(aa))==e.y;rok[j]+=right
    tg=ls[targeted]-ls[1-targeted];t['n']+=1;t['nbytes']+=len(e.raw);t['ansbytes']+=len(e.y);t['greedy_complete']+=ok;t['rank_correct']+=right;t['pgold']+=math.exp(ls[targeted]);t['bin_ce']+=max(0.,-tg)+math.log1p(math.exp(-abs(tg)));t['ns'].extend(ns);t['pref'].append(pt);t['first'].append(pt+ns[0]);t['err']=max(t['err'],err)
  for j,t in enumerate(a):t['orbits']+=1;t['greedy_orbits']+=gok[j]==len(group);t['rank_orbits']+=rok[j]==len(group)
 for t in a:
  ns=t.pop('ns');pref=t.pop('pref');ft=t.pop('first');t['greedy_cpu_reference_wall_s_incl_prefill']=1e-9*(sum(ns)+sum(pref));t['per_actual_generated_byte']=summarize(ns);t['prefill']=summarize(pref);t['time_to_first_byte']=summarize(ft)
  t['full_bpb']=-t.pop('full')/t['nbytes']/math.log(2);t['answer_bpb']=-t.pop('ans')/t['ansbytes']/math.log(2);t['binary_choice_bits']=t.pop('bin_ce')/t['n']/math.log(2);t['mean_model_probability_complete_gold']=t.pop('pgold')/t['n']
 return {'base':a[0],'bridge':a[1],'paired_whole_gain_nats':(a[0]['full_bpb']-a[1]['full_bpb'])*a[0]['nbytes']*math.log(2)}
def audit(wire_path,fold_json):
 import fold_transfer as f
 st=time.perf_counter();raw=open(wire_path,'rb').read();blob=base64.b64decode(fold_json['checkpoint_base64']);_,model=dep.unpack(blob)
 spec,g=model;wire=rf.encode(spec,g);pair=raw+wire;one,tail=split(pair); assert one==raw and tail==wire
 _,r=dep.unpack(dep.pack({},tail));base=Base(one);assert r==model
 tr=f.groups('train',2,65536);cap=max(len(l) for qq in tr for e in qq for l in e.raw.splitlines(True));G={f'used_n{n}_L2':f.groups('development',n,65536) for n in [2,4]};G.update({f'consumed_n3_L{l}':f.fresh_groups(l,65536) for l in [1,2,3]})
 sg=sanity(base,r,tr[0][0].raw);out={}
 for k,groups in G.items():out[k]=dict(digest=f.digest(groups),metrics=test(base,r,groups,cap))
 print(json.dumps(dict(wire_bytes=[len(raw),len(pair)],native_wire=tail.hex(),nn_sha256=hashlib.sha256(raw).hexdigest(),bridge_sha256=hashlib.sha256(pair).hexdigest(),full_checkpoint_b64=base64.b64encode(pair).decode(),cap=cap,causality_and_prefill_max_abs=sg,all_wall_s=time.perf_counter()-st,unopened_final=True,results=out)))
if __name__=='__main__':audit(sys.argv[1],json.load(open(sys.argv[2])))
