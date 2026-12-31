"""Fit frozen shape+pointer distributions and actual raw trigger.
No target answer, no gold referent, previous external test not loaded.
"""
import math,json,time,hashlib,collections
import numpy as np
from collections import Counter,defaultdict
from invocation_raw import expression_rows,partition,Native,LEX
from invocation_pointer import masks,fit,likelihood,rec,fwd
from invocation_shape import optimize,lookup,rwire
from native_em import load_docs,split,nested
from gsm_raw_arithmetic import basefit,uv,field
from gsm_arithmetic_deploy import packbase
from mixed_native_lm import base_arrays
from learned_composition_fit import opt
def read():
 D=[d for s,d in load_docs() if s==0 and split(d)!=0 and nested(d)!=0]
 return [d for d in D if partition(d)!=0],[d for d in D if partition(d)==0]
def corpus(D,F):
 P=[]
 for j,d in enumerate(D):
  for p,e,w,g,h,b in expression_rows(d,F):P.append((j,p,e,w,g,h,b))
 return P
def shapes_wire(S):
 w=uv(len(S))
 for g in S:w+=uv(len(g))+b''.join(field(x) for x in g)
 return w
def parse(d,p,bound):
 e=d.find(bound,p)
 if e<0:return None,None,None
 x=d[p:e];M=list(LEX.finditer(x))
 if len(M)<2 or M[0].start()!=0 or M[-1].end()!=len(x):return e+len(bound),None,None
 w=tuple(m.group() for m in M);g=tuple(x[a.end():b.start()] for a,b in zip(M,M[1:]))
 return e+len(bound),w,g
def shapeprob(C,i,K):return (C.get(i,0)+.5)/(sum(C.values())+.5*K)
def ptrlog(h,w,k):
 if not h:return -math.inf
 return likelihood(masks(h,w),*k)[0]
def modelwire(F,trigger,S,treebytes,k,gate,mode):
 return b'IVK1'+field(F.bound)+field(trigger)+bytes([gate,mode,k[0]-1,k[1],k[2]])+shapes_wire(S)+treebytes
def trigger_tree(T):
 root={}
 for i,s in enumerate(T):
  q=root
  for x in s[::-1]:q=q.setdefault(x,{})
  q.setdefault(None,[]).append(i)
 return root
def matches(root,d,p):
 q=root;ans=[]
 for x in d[:p][::-1]:
  q=q.get(x)
  if q is None:break
  ans.extend(q.get(None,()))
 return ans
def actual_trigger_data(D,F,B,T,S,tree,root,Ks):
 idx={s:i for i,s in enumerate(S)};tr=trigger_tree(T)
 out=[[] for x in T];rows=[];censored=0;overlaps=0
 for j,d in enumerate(D):
  L,_=base_arrays(d,B);nums=list(LEX.finditer(d));ii=0
  p=d.find(F.left)
  while p>=0:
   p+=len(F.left)
   ids=matches(tr,d,p)
   if ids and p<len(d):
    while ii<len(nums) and nums[ii].end()<=p:ii+=1
    h=tuple(x.group() for x in nums[:ii])
    if h:
     e,w,g=parse(d,p,F.bound)
     v=[-math.inf]*6;lp=0.;raw=None
     if e is None:
      # Exact reference prefix evaluator (rare); implemented below before fit.
      censored+=1;raw=d[p:];lp=float(L[-1]-L[p])
      C=lookup(tree,d[:p]);Cr=root[0]
      for m,k in enumerate(Ks):v[m]=prefixscore(h,S,C if m!=2 else Cr,k,F.bound,raw)-lp
      e=len(d)
     elif w is not None and g in idx:
      raw=d[p:e];lp=float(L[e]-L[p]);i=idx[g];C=lookup(tree,d[:p]);k0=Ks[0];k1=Ks[1]
      v[0]=math.log(shapeprob(C,i,len(S)))+ptrlog(h,w,k0)-lp
      v[1]=math.log(shapeprob(C,i,len(S)))+ptrlog(h,w,k1)-lp
      v[2]=math.log(shapeprob(root[0],i,len(S)))+ptrlog(h,w,k1)-lp
      v[3]=math.log(shapeprob(C,i,len(S)))+ptrlog(h,w,(256,0,0))-lp
      # Recent tuple controls. Repetition if insufficient history is proper deterministic fallback.
      for m,rev in ((4,False),(5,True)):
       z=tuple((list(reversed(h))*((len(w)+len(h)-1)//len(h)))[:len(w)])
       if not rev:z=z[::-1]
       if z==w:v[m]=math.log(shapeprob(C,i,len(S)))-lp
     # End e only used when actual native compatible. All false activations use one-byte fallback.
     i=len(rows);rows.append((j,p,e or p+1,raw,lp,v))
     for k in ids:out[k].append(i)
   p=d.find(F.left,p-len(F.left)+1)
 return rows,out,censored
def prefixscore(h,S,C,k,bound,prefix):
 """Numerically stable finite concatenation prefix reference; no gold path.
 Sum all shape/pointer paths consistent with observed prefix.
 """
 if not prefix:return 0.
 from functools import lru_cache
 H=list(reversed(h));r=rec(len(H),k[0]);T=np.stack([fwd(np.eye(len(H))[i],r,k[1],k[2]) for i in range(len(H))])
 total=0.
 for sh,g in enumerate(S):
  delim=tuple(g)+(bound,)
  @lru_cache(None)
  def cp(slot,pos,j):
   x=H[j]+delim[slot];raw=prefix[pos:pos+len(x)]
   if not x.startswith(raw):return 0.
   if len(raw)<len(x) or pos+len(x)==len(prefix):return 1.
   if slot==len(delim)-1:return 0.
   return math.fsum(T[j,z]*cp(slot+1,pos+len(x),z) for z in range(len(H)))
  total+=shapeprob(C,sh,len(S))*math.fsum(r[j]*cp(0,0,j) for j in range(len(H)))
 return math.log(total) if total>0 else -math.inf
def candidate(rows,ids,mi):
 # Actual compatible native spans may contain another trigger; exact DAG fallback
 # only if needed, otherwise separable proper renewal likelihood.
 v=np.array([rows[i][5][mi] for i in ids]);by=defaultdict(list)
 for pos,i in enumerate(ids):by[rows[i][0]].append((rows[i][1],rows[i][2],v[pos]))
 overlap=False
 for D in by.values():
  e=-1
  for p,x,l in D:
   if p<e:overlap=True;break
   if math.isfinite(l):e=max(e,x)
 if not overlap:return (*opt(v),False)
 def gain(g):
  a=g/256;b=math.log1p(-a);s=math.log(a)
  z=0.
  for D in by.values():
   F=0.;pending=defaultdict(lambda:-math.inf)
   for p,e,r in D:
    for q in sorted([q for q in pending if q<=p]):F=float(np.logaddexp(F,pending.pop(q)))
    if math.isfinite(r):pending[e]=float(np.logaddexp(pending[e],F+s+r))
    F+=b
   for w in pending.values():F=float(np.logaddexp(F,w))
   z+=F
  return z
 g,v=max([(0,0.)]+[(g,gain(g)) for g in range(1,256)],key=lambda z:z[1]);return g,v,True
def go():
 t=time.perf_counter();F=Native.load(open('learned_native_fst.bin','rb').read());D,V=read();P=corpus(D,F);S=sorted(set(x[4] for x in P));si={g:i for i,g in enumerate(S)}
 X=[masks(h,w) for j,p,e,w,g,h,b in P if h and all(x in set(h) for x in w)]
 print('fit',len(D),len(P),'covered',len(X),'max prior',max(len(m[0]) for m in X),flush=True)
 a,ta=fit(X,False);b,tb=fit(X,True);K=[tuple(a['k']),tuple(b['k']),tuple(b['k']), (256,0,0)]
 R=[(D[j][:p][::-1],si[g]) for j,p,e,w,g,h,c in P];tree,sl,tw=optimize(R,len(S));C=Counter(i for x,i in R);root=(C,{});rw=rwire(C)+uv(0)
 print('shape',len(S),'treebytes',len(tw),'rootbytes',len(rw),'seconds',time.perf_counter()-t,flush=True)
 T=Counter()
 for j,p,e,w,g,h,c in P:
  for i in range(1,len(c)+1):T[c[-i:]]+=1
 T=sorted(k for k,n in T.items() if n>=2);B=basefit(D,4);base=packbase(B,4);open('invocation_base.bin','wb').write(base)
 rows,idx,cens=actual_trigger_data(D,F,B,T,S,tree,root,K)
 print('triggers',len(T),'activations',len(rows),'censored',cens,'time',time.perf_counter()-t,flush=True)
 names=['independent','adjacent','root_shape_adjacent','uniform','copy_chronological','copy_reverse'];best=[]
 for m,name in enumerate(names):
  ww=rw if m==2 else tw;k=K[m] if m<4 else (256,0,0);u=None
  for i,s in enumerate(T):
   g,v,o=candidate(rows,idx[i],m)
   w=modelwire(F,s,S,ww,k,g,m);p=v-len(w)*8*math.log(2)
   if u is None or p>u[0]:u=(p,v,g,s,w,o,len(idx[i]))
  p,v,g,s,w,o,n=u;open('invocation_'+name+'.bin','wb').write(w)
  b=dict(arm=name,net=p,gain=v,gate=g,trigger_hex=s.hex(),wire=len(w),sha=hashlib.sha256(w).hexdigest(),overlap=o,activations=n);best.append(b);print('arm',b,flush=True)
 # actual constant competitor searches observed complete strings only, pays wire and all misses.
 inc=(0.,0.,0,b'',b'',0);N=0
 for i,s in enumerate(T):
  h=defaultdict(list)
  for j in idx[i]:
   r=rows[j]
   if r[3] is not None and r[3].endswith(F.bound):h[r[3]].append(-r[4])
  for raw,x in h.items():
   wb=b'IVL1'+field(s)+field(raw)+b'\x00';cost=len(wb)*8*math.log(2)
   if sum(x)-cost<=inc[0]:continue
   # Censored actual prefixes may match constant; handle exact prefix mass.
   v=[]
   for j in idx[i]:
    r=rows[j];v.append(-r[4] if r[3] is not None and raw.startswith(r[3]) else -math.inf)
   g,a=opt(v);p=a-cost;N+=1
   if p>inc[0]:inc=(p,a,g,s,wb[:-1]+bytes([g]),len(idx[i]))
 p,a,g,s,w,n=inc;open('invocation_literal.bin','wb').write(w)
 best.append(dict(arm='literal',net=p,gain=a,gate=g,trigger_hex=s.hex(),wire=len(w),sha=hashlib.sha256(w).hexdigest(),activations=n))
 best.append(dict(arm='off',net=0.,gain=0.,wire=0,gate=0))
 out=dict(pointer_independent=ta,pointer_adjacent=tb,shape_tree_bytes=len(tw),shape_root_bytes=len(rw),source_shapes=[list(x.hex() for x in g) for g in S],fit_arms=best,winner=max(best,key=lambda z:z['net']),base_bytes=len(base),raw_docs=len(D),conditional_docs=len(V),seconds=time.perf_counter()-t,literal_evaluated=N)
 # Freeze all actual CPs/selection before opening new conditional split.
 open('invocation_freeze.json','w').write(json.dumps(out,indent=2));print('FROZEN',out['winner'],flush=True)
if __name__=='__main__':go()
