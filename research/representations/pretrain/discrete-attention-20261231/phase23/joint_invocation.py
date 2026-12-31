"""Proper stochastic native program invocation before expression, raw FIT+wire.
Expression, learned execution, and joint segment providers share exact renewal.
"""
import math,json,time,hashlib,itertools
from collections import defaultdict,Counter
import numpy as np
from invocation_shape2 import read2,abstraction,opt_tree,lookup,copy,rw
from invocation_train import expression_rows,parse,shapeprob,shapes_wire,Native,LEX
from learned_native_fst import AI
from invocation_pipeline import eligible,predict
from alllearned_native import events as execute_events,span
from learned_composition_int import IntegerComposition
from learned_composition import assoc
from stochastic_native import lq
from stochastic_native import event_graph,fg,gatefit
from gsm_raw_arithmetic import basefit,field,uv
from gsm_arithmetic_deploy import packbase
from mixed_native_lm import base_arrays
def data():
 D,_=read2()
 def f(d):return int.from_bytes(hashlib.sha256(b'joint-invoke-v1'+d).digest(),'big')%5
 return [d for d in D if f(d)!=0],[d for d in D if f(d)==0]
def transform(d,L,F,G,S,tr,mode,X):
 A=defaultdict(dict);emap={}
 for p,e,j,g,r in X:
  if p in emap:raise ValueError('overlapping execution providers need explicit priority')
  emap[p]=(e,j,g,r);A[p][1]=(e,g,r-(L[e]-L[p]) if math.isfinite(r) else -math.inf)
 T=list(LEX.finditer(d));i=0;p=d.find(b'<<');sid={g:k for k,g in enumerate(S)};sup=[eligible(g,F,G)for g in S]
 while p>=0:
  p+=2
  if p<len(d):
   while i<len(T) and T[i].end()<=p:i+=1
   h=tuple(m.group() for m in T[:i])
   if h:
    C=tr[0] if mode<0 else lookup(tr,abstraction(d[:p],mode));probs=[shapeprob(C,k,len(S))for k in range(len(S))];mass=sum(q for q,b in zip(probs,sup)if b)
    e,w,g=parse(d,p,F.bound);ri=rj=-math.inf;ej=e
    if e is None:
     e=ej=len(d);raw=d[p:]
     qi=sum(q for q,g0 in zip(probs,S)if copy(h,g0,F.bound).startswith(raw))
     qj=sum(q for q,g0,b in zip(probs,S,sup)if b and copy(h,g0,F.bound).startswith(raw))/mass if mass else 0.
     if qi:ri=math.log(qi)-(L[e]-L[p])
     if qj:rj=math.log(qj)-(L[e]-L[p])
    elif w is not None and g in sid and copy(h,g,F.bound)==d[p:e]:
     qi=probs[sid[g]];ri=math.log(qi)-(L[e]-L[p])
     if sup[sid[g]] and mass:
      if e==len(d):ej=e;rj=math.log(qi/mass)-(L[ej]-L[p])
      else:
       j0=(0 if len(w)==2 else 2) if all(x==F.op for x in g) else 1
       if e in emap and emap[e][1]==j0:ej,_,gg,r=emap[e]
       else:
        N=G if j0==1 else F;ej,x=span(d,e,N)
        if j0<2:q=N.atom_prefix(*w,x)
        else:
         M=IntegerComposition(F,assoc(len(w)),w)
         q=M.likelihood_auto(x[:-1])[0] if x[-1:]==bytes([F.marker]) and all(y in AI for y in x[:-1]) else M.atom_prefix(x)
        r=lq(q)
       if math.isfinite(r):rj=math.log(qi/mass)+r-(L[ej]-L[p])
    A[p][0]=(e,255/256,ri)
    if mass:A[p][2]=(ej or e,255/256*mass,rj)
  p=d.find(b'<<',p-1)
 return event_graph(d,A)
def cp(base,mode,S,W,Fw,Gw,k,order):
 active=[j for j in order if k[j]]
 b=b'JNV1'+bytes([mode+1,len(active)])+b''.join(bytes([j,k[j]-1])for j in active)+field(base)
 if k[0] or k[2]:b+=field(b'<<')+field(b'=')+shapes_wire(S)+W
 if k[1] or k[2]:b+=field(Fw)+field(Gw)+bytes([0,238]) # shared composition association+local gate
 return b
def go():
 t=time.perf_counter();D,V=data();F=Native.load(open('learned_native_fst.bin','rb').read());G=Native.load(open('learned_native_fst2.bin','rb').read());Fw=open('learned_native_fst.bin','rb').read();Gw=open('learned_native_fst2.bin','rb').read()
 B=basefit(D,4);base=packbase(B,4);open('joint_invocation_base.bin','wb').write(base)
 R=[(d[:p],g)for d in D for p,e,w,g,h,z in expression_rows(d,F)];S=sorted({g for x,g in R});sid={g:i for i,g in enumerate(S)};C=Counter(sid[g]for x,g in R);root=(C,{})
 tr,l,W=opt_tree([(abstraction(x,1)[::-1],sid[g])for x,g in R],len(S));trees=[(-1,root,rw(C)+uv(0)),(1,tr,W)]
 print('fit docs',len(D),'shapes',len(S),'code',[len(z[2])for z in trees],flush=True)
 # Prepare exact learned result event probabilities once per doc. The two shape models
 # use same data and operation provider; transform uses exact finite probabilities.
 Gs=[[]for _ in trees];nll=0.;N=0
 for i,d in enumerate(D):
  L,M=base_arrays(d,B);nll-=float(L[-1]);N+=len(d)
  X=execute_events(d,F,G)
  for j,(mode,tr,w) in enumerate(trees):Gs[j].append((0,transform(d,L,F,G,S,tr,mode,X)))
  if i%1000==999:print('prep',i+1,time.perf_counter()-t,flush=True)
 arms=[]
 for j,(mode,tr,W) in enumerate(trees):
  # All meaningful structural portfolios; priors at << compete I/J, E at different boundary.
  for name,ord0 in [('off',()),('expr',(0,)),('exec',(1,)),('seq',(0,1)),('joint',(2,)),('joint_exec',(2,1)),('all_IJ',(0,2,1)),('all_JI',(2,0,1))]:
   if j and name in ('off','exec'):continue
   if ord0:(k,g),trail=gatefit(Gs[j],ord0)
   else:k=(0,0,0);g=0.;trail=[]
   w=cp(base,mode,S,W,Fw,Gw,k,ord0);name2=f'{mode}_{name}';open('JOINTINV_'+name2+'.bin','wb').write(w)
   r=dict(arm=name2,mode=mode,order=ord0,k=k,gain=g,nll=nll-g,wire=len(w),sha=hashlib.sha256(w).hexdigest(),priced=nll-g+len(w)*8*math.log(2),trace=trail);arms.append(r);print('arm',r,flush=True)
 freeze=dict(arms=arms,winner=min(arms,key=lambda x:x['priced']),fit_docs=len(D),fit_bytes=N,base_nll=nll,fit_seconds=time.perf_counter()-t)
 open('joint_invocation_freeze.json','w').write(json.dumps(freeze,indent=2));print('FROZEN',freeze['winner'],flush=True)
 # One new conditional evaluation after all models frozen.
 Gs=[[]for _ in trees];bl=0.;N=0;C=[Counter(),Counter()]
 for d in V:
  L,M=base_arrays(d,B);bl-=float(L[-1]);N+=len(d)
  X=execute_events(d,F,G)
  for j,(mode,tr,W) in enumerate(trees):Gs[j].append((0,transform(d,L,F,G,S,tr,mode,X)))
  for p,e,w,g,h,z in expression_rows(d,F):
   ok=eligible(g,F,G)
   for j,(mode,tr,W) in enumerate(trees):
    Q=C[j];Q['all']+=1;Q['target_supported']+=ok
    if not h or not d[:p].endswith(b'<<'):continue
    c=tr[0] if mode<0 else lookup(tr,abstraction(d[:p],mode));sup=[i for i,g0 in enumerate(S)if eligible(g0,F,G)]
    sp=max(sup,key=lambda i:(shapeprob(c,i,len(S)),-i)) if sup else None
    if sp is None:continue
    pred=copy(h,S[sp],F.bound);v=predict(pred,F,G);end=d.find(bytes([F.marker]),e);target=d[e:end+1] if end>=0 else None
    Q['offered']+=1;Q['expr_exact']+=pred==d[p:e];Q['joint_exact']+=pred==d[p:e] and v is not None and v==target
    if ok:Q['supported_expr_exact']+=pred==d[p:e];Q['supported_joint_exact']+=pred==d[p:e] and v is not None and v==target
 for r in arms:
  j=0 if r['mode']<0 else 1;g=sum(fg(G,r['k'],r['order'])for s,G in Gs[j]);r['cond_gain']=g;r['cond_bpb']=(bl-g)/(N*math.log(2));r['cond_priced']=bl-g+r['wire']*8*math.log(2);print('eval',r,flush=True)
 out=dict(freeze=freeze,conditional_docs=len(V),conditional_bytes=N,base_bpb=bl/(N*math.log(2)),capability_viterbi=[dict(z)for z in C],seconds=time.perf_counter()-t,scope='new nested conditional split; capability-aware modal pipeline not Q-only or full stochastic greedy')
 open('joint_invocation_result.json','w').write(json.dumps(out,indent=2))
if __name__=='__main__':go()
