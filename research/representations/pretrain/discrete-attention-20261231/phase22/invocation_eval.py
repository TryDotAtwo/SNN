"""One newly nested conditional raw evaluation, frozen model CPs; no old TEST."""
import math,json,hashlib,time,pathlib
import numpy as np
from collections import defaultdict,Counter
from invocation_train import read,parse,shapeprob,ptrlog,Native,LEX,expression_rows
from invocation_deploy import Invocation
from invocation_pointer import rec,fwd
from gsm_arithmetic_deploy import unpackbase
from mixed_native_lm import base_arrays,probs
def gain(E,g):
 if not g:return 0.
 a=g/256;s=math.log(a);b=math.log1p(-a);F=0.;pending=defaultdict(lambda:-math.inf)
 for p,e,r in E:
  for q in sorted([q for q in pending if q<=p]):F=float(np.logaddexp(F,pending.pop(q)))
  if math.isfinite(r):pending[e]=float(np.logaddexp(pending[e],F+s+r))
  F+=b
 for w in pending.values():F=float(np.logaddexp(F,w))
 return F
def fastprob(M,h,w,g,prefix):
 if M.literal:return 1. if M.constant.startswith(w) else 0.
 raise RuntimeError
def events(d,L,M):
 E=[];p=d.find(M.trigger);cnt=0;complete=0;good=0
 while p>=0:
  p+=len(M.trigger)
  if p<len(d):
   H=tuple(x.group() for x in LEX.finditer(d[:p]))
   if H:
    cnt+=1
    if M.literal:
     e=min(len(d),p+len(M.constant));q=1. if M.constant.startswith(d[p:e]) else 0.
     lp=math.log(q) if q else -math.inf
    else:
     e,w,g=parse(d,p,M.bound);lp=-math.inf
     if e is None:
      e=len(d);fn=M.source(d[:p]);q=fn(d[p:e]);lp=math.log(q.numerator)-math.log(q.denominator) if q else -math.inf
     elif w is not None and g in M.sid:
      complete+=1;C=M.context(d[:p]);sp=math.log(shapeprob(C,M.sid[g],len(M.shapes)))
      if M.mode in (4,5):
       a=(tuple(reversed(H))*((len(w)+len(H)-1)//len(H)))[:len(w)]
       if M.mode==4:a=a[::-1]
       if a==w:lp=sp
      else:lp=sp+ptrlog(H,w,M.k)
    if math.isfinite(lp):
     good+=1;lp-=float(L[e]-L[p])
    E.append((p,e,lp))
  p=d.find(M.trigger,p-len(M.trigger)+1)
 return E,cnt,complete,good
def viterbi(M,prefix):
 if not prefix.endswith(M.trigger):return None
 H=tuple(reversed([x.group() for x in LEX.finditer(prefix)]))
 if not H:return None
 if M.literal:return M.constant
 C=M.context(prefix);K=len(M.shapes);N=len(H);best=None
 if M.mode in (4,5):
  for i,g in enumerate(M.shapes):
   k=len(g)+1;a=(H*((k+N-1)//N))[:k]
   if M.mode==4:a=a[::-1]
   v=math.log(shapeprob(C,i,K));x=b''.join(a+b for a,b in zip(a,g+(M.bound,)))
   if best is None or v>best[0]:best=(v,x)
  return best[1]
 r=rec(N,M.k[0]);T=np.stack([fwd(np.eye(N)[i],r,M.k[1],M.k[2]) for i in range(N)])
 with np.errstate(divide='ignore'):v=np.log(r);T=np.log(T)
 paths={1:(float(v.max()),[int(np.argmax(v))])};prev=[]
 for j in range(2,max(map(len,M.shapes))+2):
  a=v[:,None]+T;z=np.argmax(a,axis=0);v=a[z,np.arange(N)];prev.append(z)
  i=int(np.argmax(v));q=[i]
  for z in reversed(prev):i=int(z[i]);q.append(i)
  paths[j]=(float(v.max()),q[::-1])
 for i,g in enumerate(M.shapes):
  v,q=paths[len(g)+1];v+=math.log(shapeprob(C,i,K));x=b''.join(H[j]+b for j,b in zip(q,g+(M.bound,)))
  if best is None or v>best[0]:best=v,x
 return best[1]
def go():
 t=time.perf_counter();R=json.load(open('invocation_freeze.json'));D,V=read();B,o=unpackbase(open('invocation_base.bin','rb').read());F=Native.load(open('learned_native_fst.bin','rb').read())
 A=[]
 for x in R['fit_arms']:
  if not x.get('wire'):continue
  p=pathlib.Path('invocation_'+x['arm']+'.bin');w=p.read_bytes();assert hashlib.sha256(w).hexdigest()==x['sha'];A.append((x,Invocation(w)))
 print('FROZEN verified',len(A),len(V),flush=True)
 stats={x['arm']:defaultdict(float) for x,m in A};base=N=0;exprs=0
 for d in V:
  L,_=base_arrays(d,B);base-=L[-1];N+=len(d);E=expression_rows(d,F);exprs+=len(E)
  for a,m in A:
   X,n,c,g=events(d,L,m);z=stats[a['arm']];z['gain']+=gain(X,m.gate);z['activations']+=n;z['complete_parse']+=c;z['nonzero']+=g
   for p,e,w,q,h,b in E:
    # no output or answer used for generating predicted expression.
    pred=viterbi(m,d[:p]);z['offered_expr']+=pred is not None;z['viterbi_exact']+=pred==d[p:e]
 out=[]
 for a,m in A:
  z=dict(stats[a['arm']]);z.update(arm=a['arm'],wire=a['wire'],bpb=(base-z['gain'])/(N*math.log(2)),net=z['gain']-a['wire']*8*math.log(2))
  out.append(z);print(z,flush=True)
 result=dict(arms=out,base_bpb=base/(N*math.log(2)),docs=len(V),bytes=N,expression_starts=exprs,seconds=time.perf_counter()-t,scope='new nested prior FIT conditional raw split; Viterbi derivation not full-lm greedy or Q-only')
 pathlib.Path('invocation_eval_result.json').write_text(json.dumps(result,indent=2));print('RESULT',result,flush=True)
if __name__=='__main__':go()
