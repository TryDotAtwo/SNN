"""Adaptive exact whole-corpus macro training of actual QHRT low-bit recurrence.
No per-minibatch replay or line search. Exact accepted TRAIN checkpoints.
"""
import collections,functools,hashlib,json,math,resource,sys,time
import numpy as np
import qrnn as Q
import qhrt as H
@functools.lru_cache(maxsize=None)
def factors(a,s):return H.ints(a,s)
def score_logs(logs,events,es,A):
 # Constant stored alphabet/tree and observed raw history => same number path factors.
 hist=np.zeros(2*(2*A+1),np.int64)
 for l,(r,b) in zip(logs,events):
  if len(b):hist+=np.bincount((l+A)*2+b,minlength=len(hist)).astype(np.int64)
 sc=Q.Score();sc.N=int(hist.sum(dtype=np.int64))
 for i in np.flatnonzero(hist):
  a=int(i)//2-A;b=int(i)%2;w=factors(a,es);n=int(hist[i])
  sc.Z[w[2]]+=n;sc.Z[w[b]]-=n
 return sc
class State:
 def __init__(self,cp,x,events,old=None):
  self.cp=cp;self.net=H.Net(cp);self.X=None;self.T=None
  self.reused_trace=False;self.A=7*(7*self.net.h+8)
  if old is not None and all(s==t and np.array_equal(u,v) for (u,s),(v,t) in zip(self.net.q[:-1],old.net.q[:-1])):
   self.F=old.F;self.X=old.X;self.reused_trace=True
   if self.net.es==old.net.es:self.T=old.T
  else:self.F,_=H.trace(self.net,x)
  self.logs=[self.net.dot(self.F[r],self.net.HW[:,j]) for j,(r,b) in enumerate(events)]
  self.score=score_logs(self.logs,events,self.net.es,self.A)
 def warm(self):return self.X is not None and self.T is not None
 def cached_head(self,x,events):
  if self.X is None:self.X=[self.F[r] for r,b in events]
  if self.T is None:self.T=H.Table(self.A,self.net.es,x.size)
 def payload_bytes(self):
  return self.F.nbytes+sum(l.nbytes for l in self.logs)+(0 if self.X is None else sum(z.nbytes for z in self.X))
def representation(p,m,v,steps,cp0,a,h,tree,x,y,order,sec,end):
 # Candidate copies and optimizer state are never committed before exact full score.
 p=[u.copy() for u in p];m=[u.copy() for u in m];v=[u.copy() for u in v];steps=list(steps)
 net=H.Net(cp0);cp=cp0;updates=seen=0
 for j in range(0,len(order),H.BDOC):
  if sec()>=end:break
  ii=order[j:j+H.BDOC];g=H.batch(net,x[:,ii],y[:,ii]);updates+=1;nn=len(ii)*H.DOC;seen+=nn
  for k in range(len(p)):
   z=g[k]/nn;m[k]=.9*m[k]+.1*z;v[k]=.999*v[k]+.001*z*z;steps[k]+=1
   mh=m[k]/(1-.9**steps[k]);vh=v[k]/(1-.999**steps[k])
   p[k]-=(.001*mh/(np.sqrt(vh)+1e-8)).astype(np.float32)
  cp=H.quant(a,h,tree,p);net=H.Net(cp)
 return p,m,v,steps,cp,updates,seen
def exact_head(state,x,events,sec,end,C):
 net=state.net;initial=state.score;oldcp=state.cp;state.cached_head(x,events);q=net.HW.copy()
 priority=[]
 for j,(X,l,(r,b)) in enumerate(zip(state.X,state.logs,events)):
  if not len(b):continue
  grad=X.astype(np.float32).T@(H.prob(l,net.es)-b).astype(np.float32)
  room=np.where(grad>0,q[:,j]+7,7-q[:,j]);p=np.abs(grad)*room/len(b)
  priority.extend((-float(v),j,k) for k,v in enumerate(p))
 priority.sort();accepted=coords=0
 for _,j,k in priority:
  if sec()>=end:break
  X,l,b=state.X[j],state.logs[j],events[j][1];z=X[:,k].astype(np.int64);q0=int(q[k,j]);qn=H.coord(l,z,b,q0,state.T,C)
  C['coordinates']+=1;coords+=1
  if qn!=q0:
   l+=(qn-q0)*z;q[k,j]=qn;accepted+=1;C['accepted']+=1
 state.cp=H.pack(net.a,net.h,net.tree,net.q[:-1]+[(q,net.hs)])
 state.net=H.Net(state.cp);state.score=score_logs(state.logs,events,state.net.es,state.A)
 cmp=Q.cmp(state.score,initial)
 assert cmp>=0 and (accepted==0 or cmp>0)
 if not accepted:assert state.cp==oldcp
 return coords,accepted,cmp
def run(raw,seconds,output):
 st=time.perf_counter();sec=lambda:time.perf_counter()-st
 a=sorted(set(raw));K=len(a)+int(len(a)<256);tree=H.huffman(raw,a);h=1
 while H.wiresize(len(a),h+1)<=H.CAP:h+=1
 assert H.wiresize(len(a),h)<=H.CAP
 p=H.init(K,h);m=[np.zeros_like(z) for z in p];v=[np.zeros_like(z) for z in p];steps=[0]*len(p)
 cp=H.quant(a,h,tree,p);x,y=Q.ids(raw,a);ev=H.nodeevents(H.Net(cp),y.reshape(-1));state=State(cp,x,ev)
 rng=np.random.default_rng(0);C=collections.Counter();history=[];rates={'rep':None,'head_fresh':None,'head_warm':None}
 first_bits=state.score.bits();initial_sha=H.stamp(cp);tried_head=False;attempted_updates=accepted_updates=gradient_bytes=accepted_gradient_bytes=0
 rep_accept=rep_reject=rep_neutral=head_resets=reused_traces=0;stop='wall'
 print(json.dumps(dict(kind='initial',wall=sec(),bits=first_bits,wire=len(cp),hidden=h,sha256=initial_sha)),flush=True)
 while sec()<seconds:
  hkind='head_warm' if state.warm() else 'head_fresh';hrate=rates[hkind]
  if hkind=='head_warm' and hrate is None:hrate=rates['head_fresh']
  rr=rates['rep']
  if rr is None:kind='rep'
  elif not tried_head:kind=hkind
  elif max(rr or 0.,hrate or 0.)<=0:stop='no_observed_positive_action';break
  else:kind=hkind if (hrate or 0.)>(rr or 0.) else 'rep'
  begin=sec();before=state.score.bits();pre=dict(rates);oldsha=H.stamp(state.cp)
  row=dict(action=kind,begin=begin,before=before,prior_rates=pre,old_sha256=oldsha)
  if kind=='rep':
   order=rng.permutation(x.shape[1])
   p2,m2,v2,s2,cp2,updates,seen=representation(p,m,v,steps,state.cp,a,h,tree,x,y,order,sec,seconds)
   if not updates:break
   attempted_updates+=updates;gradient_bytes+=seen
   mid=sec();same=(cp2==state.cp)
   cand=state if same else State(cp2,x,ev,state)
   cmp=Q.cmp(cand.score,state.score)
   predicted=cand.score.bits()
   if cmp>=0:
    p,m,v,steps=p2,m2,v2,s2;state=cand;rep_accept+=1;rep_neutral+=int(cmp==0)
    accepted_updates+=updates;accepted_gradient_bytes+=seen
    reused_traces+=int(same or cand.reused_trace)
   else:rep_reject+=1
   row.update(updates=updates,gradient_bytes=seen,stage_proposal_sec=mid-begin,stage_score_sec=sec()-mid,candidate_bits=predicted,
    exact_sign=cmp,accepted=cmp>=0,reused_trace=bool(same or cand.reused_trace),candidate_sha256=H.stamp(cp2))
  else:
   tried_head=True;coords,accepted,cmp=exact_head(state,x,ev,sec,seconds,C)
   if accepted:
    # Quantized head physical dyadic value exactly representable in this learned FP32 range.
    p[-1]=H.real(state.net.HW,state.net.hs).copy();m[-1]=np.zeros_like(p[-1]);v[-1]=np.zeros_like(p[-1]);steps[-1]=0;head_resets+=1
    # Verify re-encoding master preserves physical head and all recurrent tensors exactly.
    qq=Q.qarray(p[-1]);A,s=qq;B,t=state.net.q[-1];S=max(s,t)
    assert np.array_equal(A.astype(object)*(1<<(S-s)),B.astype(object)*(1<<(S-t)))
   row.update(coordinates=coords,head_edits=accepted,exact_sign=cmp,accepted=True)
  after=state.score.bits();duration=sec()-begin;gain=max(0.,before-after)
  rates[kind]=gain/duration if duration>0 else 0.
  row.update(after=after,gain_bits=gain,duration=duration,wall=sec(),rates=dict(rates),new_sha256=H.stamp(state.cp),
    cache_payload_bytes=state.payload_bytes(),head_workspace=state.warm())
  history.append(row);print(json.dumps(row),flush=True)
 # Independent full decoded score/actual recurrence and wire, not merely cached algebra.
 final=State(state.cp,x,ev);assert Q.cmp(final.score,state.score)==0
 with open(output,'wb') as f:f.write(state.cp)
 print(json.dumps(dict(type='MACRO',wall=sec(),stop=stop,wire=len(state.cp),hidden=h,parameters=sum(z.size for z in p),train_bits=final.score.bits(),train_bpb=final.score.bits()/len(raw),
  initial_bits=first_bits,actions=len(history),rep_accept=rep_accept,rep_reject=rep_reject,rep_neutral=rep_neutral,head_resets=head_resets,
  attempted_updates=attempted_updates,accepted_updates=accepted_updates,gradient_bytes=gradient_bytes,accepted_gradient_bytes=accepted_gradient_bytes,reused_traces=reused_traces,
  head_counters=dict(C),exact_counters=dict(Q.COUNTS),factor_cache=factors.cache_info().currsize,ln_cache=len(Q.LOGCACHE),
  master_Adam_bytes=sum(z.nbytes for z in p+m+v),peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,sha256=H.stamp(state.cp),history=history)),flush=True)
def check():
 from fractions import Fraction as F
 raw=b'abacabadcbabadaa'*16;a=sorted(set(raw));K=len(a)+1;tree=H.huffman(raw,a);h=3;p=H.init(K,h)
 cp=H.quant(a,h,tree,p);x,y=Q.ids(raw,a);ev=H.nodeevents(H.Net(cp),y.reshape(-1));st=State(cp,x,ev)
 def brute(cp):
  net=H.Net(cp);z=np.zeros((1,net.h),np.int64);P=F(1)
  for xx,yy in zip(x,y):
   z,_=net.step(z,xx);P*=net.distribution(z[0])[int(yy[0])]
  return P
 v=brute(cp);assert abs(st.score.bits()-(math.log2(v.denominator)-math.log2(v.numerator)))<1e-8
 q=st.net.HW.copy();q[0,0]=q[0,0]+1 if q[0,0]<7 else q[0,0]-1
 cp2=H.pack(a,h,tree,st.net.q[:-1]+[(q,st.net.hs)])
 st2=State(cp2,x,ev,st);w=brute(cp2);assert st2.reused_trace and st.F is st2.F
 assert Q.cmp(st2.score,st.score)==((w>v)-(w<v))
 assert abs(st2.score.bits()-H.fullscore(cp2,raw))<1e-8
 C=collections.Counter();before=st2.score.bits();clock=time.perf_counter
 n,ed,sg=exact_head(st2,x,ev,lambda:clock()-0,clock()+20.,C)
 assert Q.cmp(State(st2.cp,x,ev).score,st2.score)==0 and st2.score.bits()<=before+1e-8
 print(json.dumps(dict(full_factor_exact=True,shared_trace=True,head_coords=n,head_edits=ed,head_sign=sg)),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='check':check()
 elif sys.argv[1]=='train':run(open(sys.argv[2],'rb').read(),float(sys.argv[3]),sys.argv[4])
 elif sys.argv[1]=='ste':H.train_ste(open(sys.argv[2],'rb').read(),float(sys.argv[3]),sys.argv[4])
