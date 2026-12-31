"""Conditional native expression routing, all recurring contiguous lexical phrases.
No numerical values or operation dictionary in the feature input. Exact raw renewal
selection; a local coordinate proposal is ranked by independent-event likelihood,
then accepted only when actual full raw likelihood pays for wire.
"""
import math,time,json,hashlib,re
from collections import Counter,defaultdict
import numpy as np
from prose_shape import read3,visible
from invocation_shape2 import copy,gfit,rw,opt_tree,abstraction,lookup
from invocation_train import Native,LEX,parse,expression_rows,shapes_wire,shapeprob
from invocation_eval import gain
from invocation_pipeline import eligible,predict
from gsm_raw_arithmetic import basefit,field,uv
from gsm_arithmetic_deploy import packbase
from mixed_native_lm import base_arrays
from learned_composition_fit import opt
LOG2=math.log(2)
def words(x,marker):
 # Last observed native segment boundary, lexeme classes selected by raw bytes.
 x=x.rsplit(bytes([marker]),1)[-1];out=[];p=0
 for m in LEX.finditer(x):
  out.extend(re.findall(rb'[A-Za-z_]+|[^A-Za-z_\s]+',x[p:m.start()].lower()));out.append(b'');p=m.end()
 out.extend(re.findall(rb'[A-Za-z_]+|[^A-Za-z_\s]+',x[p:].lower()));return tuple(out)
def features(rows):
 # Recurring phrase trie, grouped by identical event incidence. Every extension
 # has a subset of parent's occurrences. Same incidence => shortest wire.
 occ=defaultdict(list)
 for i,w in enumerate(rows):
  for j,c in enumerate(w):occ[c].append((i,j))
 best={};stack=[((c,),a) for c,a in occ.items()];N=len(rows)
 while stack:
  f,a=stack.pop();ids=frozenset(i for i,j in a);wire=phrasewire(f)
  # At most ln2 per event from doubling one class, even with mixture.
  if len(ids)*LOG2 <= (len(wire)+2)*8*LOG2:continue
  if ids not in best or (len(wire),f)<(len(phrasewire(best[ids])),best[ids]):best[ids]=f
  G=defaultdict(list)
  for i,j in a:
   k=j+len(f)
   if k<len(rows[i]):G[rows[i][k]].append((i,j))
  stack.extend((f+(c,),R)for c,R in G.items())
 return [(f,np.array(sorted(ids),np.int32))for ids,f in best.items()]
def phrasewire(f):return uv(len(f))+b''.join(field(a)for a in f)
def modelwire(S,C,g,rows,route):
 return b'PSL1'+bytes([g,route])+shapes_wire(S)+rw(C)+uv(len(rows))+b''.join(phrasewire(f)+uv(c)+bytes([w+1])for f,c,w in rows)
def match(w,f):return any(w[i:i+len(f)]==f for i in range(len(w)-len(f)+1))
def probs(C,w,model):
 p=C.copy()
 for f,c,z in model:
  if match(w,f):p[c]*=2.**z
 return p/p.sum()
def setup(D,B,F,S):
 E=[];meta=[];base=0;N=0;sid={g:i for i,g in enumerate(S)}
 for d in D:
  L,_=base_arrays(d,B);base-=float(L[-1]);N+=len(d);T=list(LEX.finditer(d));i=0;p=d.find(b'<<');R=[]
  while p>=0:
   p+=2
   if p<len(d):
    while i<len(T)and T[i].end()<=p:i+=1
    h=tuple(m.group()for m in T[:i])
    if h:
     e,a,g=parse(d,p,F.bound);v=visible(d[:p],S,F.bound,b'<<');w=words(d[:p],F.marker);target=-1
     if e is None:
      e=len(d);raw=d[p:];cs=tuple(j for j,g0 in enumerate(S)if copy(h,g0,F.bound).startswith(raw))
     elif a is not None and g in sid and copy(h,g,F.bound)==d[p:e]:cs=(sid[g],);target=sid[g]
     else:cs=()
     lp=-float(L[e]-L[p]);k=len(meta);meta.append((w,v,cs,lp,target));R.append((p,e,k))
   p=d.find(b'<<',p-1)
  E.append(R)
 return E,meta,base,N
def ev(E,M,C,rows,route):
 Q=[]
 for w,v,cs,l,t in M:
  p=probs(C,w,rows)if route and not v else C/C.sum()
  if route and v:
   p=np.zeros_like(C);p[v]=C[v];p/=p.sum()
  q=sum(p[j]for j in cs);Q.append(math.log(q)+l if q else -math.inf)
 return [[(p,e,Q[k])for p,e,k in D]for D in E]
def evaluate(E,M,S,C,rows,route):
 q=ev(E,M,C,rows,route);g,v=gfit(q);W=modelwire(S,Counter({i:int(x-.5) for i,x in enumerate(C)if x>.5}),g,rows,route);return g,v,W,v-len(W)*8*LOG2

def train(E,M,S,C):
 g,v,W,net=evaluate(E,M,S,C,[],1);cur=[];log=[dict(gate=g,gain=v,wire=len(W),net=net)];ix=[i for i,(w,vis,cs,l,t)in enumerate(M)if not vis and t>=0];A=[M[i]for i in ix];K=len(S);F=features([w for w,v,cs,l,t in A]);y=np.array([t for w,v,cs,l,t in A]);lp=np.array([l for w,v,cs,l,t in A]);P=np.tile(C/C.sum(),(len(A),1));used=set();print('features',len(F),'compatible',len(A),flush=True)
 while True:
  # Stable mixture posterior; raw independent-event objective is only ranking.
  gg=g/256.;p0=P[np.arange(len(A)),y];a=np.log(p0)+lp+math.log(max(gg,1e-300));b=math.log(max(1-gg,1e-300));norm=np.logaddexp(a,b);best=None
  for f,I in F:
   pr=P[I];old=norm[I];tar=y[I];wid=len(phrasewire(f))
   for z in (-1,1):
    alpha=2.**z;den=1+(alpha-1)*pr;ratio=1/den;ratio[np.arange(len(I)),tar]*=alpha
    dif=np.logaddexp(a[I,None]+np.log(ratio),b)-old[:,None];scores=dif.sum(axis=0)
    for c in np.argsort(scores)[::-1]:
     key=(f,int(c));cost=(wid+len(uv(int(c)))+1)*8*LOG2
     if scores[c]<=cost:break
     if key not in used:
      s=float(scores[c]-cost)
      if best is None or s>best[0]:best=(s,f,int(c),z,I)
      break
  if best is None:break
  _,f,c,z,I=best;used.add((f,c));trial=cur+[(f,c,z)];gg,vv,ww,nn=evaluate(E,M,S,C,trial,1)
  if nn>net+1e-9:
   cur=trial;g,v,W,net=gg,vv,ww,nn;P[I,c]*=2.**z;P[I]/=P[I].sum(axis=1,keepdims=True);q=dict(gate=g,gain=v,wire=len(W),net=net,feature=[x.hex()for x in f],shape=c,weight=z);log.append(q);print('accept',q,flush=True)
  else:print('reject exact',best[0],nn-net,flush=True);break
 return cur,log,(g,v,W,net)
def go():
 t=time.perf_counter();F=Native.load(open('learned_native_fst.bin','rb').read());G=Native.load(open('learned_native_fst2.bin','rb').read());D,V=read3();B=basefit(D,4);S=sorted({g for d in D for p,e,w,g,h,c in expression_rows(d,F)});sid={g:i for i,g in enumerate(S)};C0=Counter(sid[g]for d in D for p,e,w,g,h,c in expression_rows(d,F));C=np.array([C0[i]+.5 for i in range(len(S))]);E,M,bl,N=setup(D,B,F,S);arms=[]
 for name,route,R in [('root',0,[]),('visible',1,[])]:
  g,v,W,n=evaluate(E,M,S,C,R,route);arms.append(dict(name=name,route=route,gate=g,gain=v,wire=len(W),net=n,features=[]));open('prose_lexical_'+name+'.bin','wb').write(W)
 R,trace,(g,v,W,n)=train(E,M,S,C);arms.append(dict(name='lexical',route=1,gate=g,gain=v,wire=len(W),net=n,features=[([x.hex()for x in f],c,z)for f,c,z in R]));open('prose_lexical_lexical.bin','wb').write(W);freeze=dict(arms=arms,trace=trace,fit_bytes=N,fit_docs=len(D),fit_base_nll=bl,seconds=time.perf_counter()-t);open('prose_lexical_freeze.json','w').write(json.dumps(freeze,indent=2));print('FROZEN',arms,flush=True)
 E,M,bl,N=setup(V,B,F,S);J=[[],[],R];K=[Counter()for _ in arms]
 for j,a in enumerate(arms):
  v=sum(gain(d,a['gate'])for d in ev(E,M,C,J[j],a['route']));a['conditional_gain']=v;a['conditional_bpb']=(bl-v)/(N*LOG2);a['conditional_net']=v-a['wire']*8*LOG2
 for d in V:
  for p,e,w,g,h,b in expression_rows(d,F):
   if not h or not d[:p].endswith(b'<<'):continue
   vis=visible(d[:p],S,F.bound,b'<<');kind='visible'if vis else 'no_immediate';sup=eligible(g,F,G)
   for j,a in enumerate(arms):
    q=probs(C,words(d[:p],F.marker),J[j]) if a['route']and not vis else C/C.sum()
    if a['route']and vis:q=np.zeros_like(C);q[vis]=C[vis];q/=q.sum()
    z=int(q.argmax());pred=copy(h,S[z],F.bound);v=predict(pred,F,G);k=d.find(bytes([F.marker]),e);target=d[e:k+1]if k>=0 else None;Z=K[j];Z[kind+'_all']+=1;Z[kind+'_shape']+=S[z]==g;Z[kind+'_expr']+=pred==d[p:e];Z[kind+'_supported']+=sup;Z[kind+'_joint']+=sup and pred==d[p:e] and v is not None and v==target
 for a,k in zip(arms,K):a['counts']=dict(k)
 out=dict(freeze=freeze,conditional_docs=len(V),conditional_bytes=N,base_bpb=bl/(N*LOG2),seconds=time.perf_counter()-t);open('prose_lexical_result.json','w').write(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':go()
