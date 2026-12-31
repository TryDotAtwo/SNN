"""Canonical value-renaming invariant representation, proper shape suffix model."""
import math,json,time,hashlib
from collections import Counter,defaultdict
from invocation_train import read,expression_rows,Native,LEX,parse,shapeprob,shapes_wire
from invocation_eval import gain
from invocation_pipeline import predict,eligible
from native_em import load_docs,split,nested
from gsm_raw_arithmetic import basefit,uv,field
from gsm_arithmetic_deploy import packbase
from mixed_native_lm import base_arrays
from learned_composition_fit import opt
def abstraction(x,mode):
 if mode==0:return tuple(x)
 out=[];pos=0;last={};i=0
 for m in LEX.finditer(x):
  out.extend(x[pos:m.start()]);v=m.group()
  rank=i-last[v] if v in last else 0
  out.append(256+rank if mode==2 else 256);last[v]=i;i+=1;pos=m.end()
 out.extend(x[pos:]);return tuple(out)
def rw(C):return uv(len(C))+b''.join(uv(k)+uv(v) for k,v in sorted(C.items()))
def ew(e):return uv(len(e))+b''.join(uv(v) for v in e)
def opt_tree(rows,K):
 def build(R,depth):
  C=Counter(j for x,j in R);den=sum(C.values())+K*.5
  baseline=sum(n*math.log((n+.5)/den)for n in C.values());groups=defaultdict(list)
  for x,j in R:
   if depth<len(x):groups[x[depth]].append((x,j))
  O=[]
  for c,A in groups.items():
   w=A[0][0];d=min(len(x) for x,j in A)
   for x,j in A[1:]:
    i=depth+1
    while i<d and w[i]==x[i]:i+=1
    d=i
   e=w[depth:d];node,s,wb=build(A,d);old=sum(math.log((C[j]+.5)/den)for x,j in A)
   O.append((s-old-(len(ew(e))+len(wb))*8*math.log(2),e,node,s,old,wb))
  O.sort(key=lambda x:(-x[0],x[1]));r=rw(C);body=b'';ss=baseline;W=r+uv(0);value=ss-len(W)*8*math.log(2);best=(C,{},ss,W);child={}
  for i,(z,e,n,s,o,w) in enumerate(O,1):
   ss+=s-o;child[e[0]]=(e,n);body+=ew(e)+w;W=r+uv(i)+body;v=ss-len(W)*8*math.log(2)
   if v>value:value=v;best=(C,child.copy(),ss,W)
  return (best[0],best[1]),best[2],best[3]
 return build(rows,0)
def lookup(t,x):
 i=0;x=x[::-1]
 while i<len(x) and x[i] in t[1]:
  e,n=t[1][x[i]]
  if x[i:i+len(e)]!=e:break
  i+=len(e);t=n
 return t[0]
def copy(h,g,bound):
 k=len(g)+1;H=tuple(reversed(h));a=(H*((k+len(H)-1)//len(H)))[:k][::-1]
 return b''.join(x+y for x,y in zip(a,g+(bound,)))
def read2():
 D,_=read()
 def f(d):return int.from_bytes(hashlib.sha256(b'invocation-shape-v2'+d).digest(),'big')%5
 return [d for d in D if f(d)!=0],[d for d in D if f(d)==0]
def prep(D,B,F,S,trees,trigger):
 E=[[]for _ in trees];base=N=0;R=[];sid={g:i for i,g in enumerate(S)}
 for d in D:
  L,_=base_arrays(d,B);base-=float(L[-1]);N+=len(d);T=list(LEX.finditer(d));i=0;p=d.find(trigger);out=[[]for _ in trees]
  while p>=0:
   p+=len(trigger)
   if p<len(d):
    while i<len(T) and T[i].end()<=p:i+=1
    h=tuple(m.group() for m in T[:i])
    if h:
     e,w,g=parse(d,p,F.bound)
     for j,(mode,t) in enumerate(trees):
      C=t[0] if mode<0 else lookup(t,abstraction(d[:p],mode));lp=-math.inf
      if e is None:
       e=len(d);raw=d[p:];q=sum(shapeprob(C,k,len(S)) for k,g0 in enumerate(S)if copy(h,g0,F.bound).startswith(raw))
       if q:lp=math.log(q)-float(L[e]-L[p])
      elif w is not None and g in sid and copy(h,g,F.bound)==d[p:e]:
       lp=math.log(shapeprob(C,sid[g],len(S)))-float(L[e]-L[p])
      out[j].append((p,e,lp))
   p=d.find(trigger,p-len(trigger)+1)
  for j,z in enumerate(out):E[j].append(z)
 return E,base,N
def gfit(E):
 v=[];over=False
 for D in E:
  e=-1
  for p,x,l in D:
   if p<e:over=True
   if math.isfinite(l):e=max(e,x)
   v.append(l)
 if not over:return opt(v)
 return max([(0,0.)]+[(i,sum(gain(x,i) for x in E))for i in range(1,256)],key=lambda x:x[1])
def go():
 t=time.perf_counter();F=Native.load(open('learned_native_fst.bin','rb').read());G=Native.load(open('learned_native_fst2.bin','rb').read());D,V=read2();B=basefit(D,4);base=packbase(B,4);open('invocation_shape2_base.bin','wb').write(base)
 R=[(d[:p],g)for d in D for p,e,w,g,h,c in expression_rows(d,F)];S=sorted({g for x,g in R});sid={g:i for i,g in enumerate(S)};C=Counter(sid[g]for x,g in R);root=(C,{})
 trees=[(-1,root)];W=[rw(C)+uv(0)]
 for mode in range(3):
  tr,l,w=opt_tree([(abstraction(x,mode)[::-1],sid[g])for x,g in R],len(S));trees.append((mode,tr));W.append(w);print('tree',mode,len(w),'seconds',time.perf_counter()-t,flush=True)
 trigger=b'<<';E,bl,N=prep(D,B,F,S,trees,trigger);arms=[]
 for j,(mode,tr) in enumerate(trees):
  g,v=gfit(E[j]);wire=b'IVK2'+field(F.bound)+field(trigger)+bytes([mode+1,g])+shapes_wire(S)+W[j];name='invocation_shape2_'+str(mode)+'.bin';open(name,'wb').write(wire)
  row=dict(mode=mode,gate=g,gain=v,wire=len(wire),net=v-len(wire)*8*math.log(2),sha=hashlib.sha256(wire).hexdigest());arms.append(row);print('fit arm',row,flush=True)
 freeze=dict(arms=arms,winner=max(arms,key=lambda r:r['net']),fit_docs=len(D),fit_bytes=N,fit_base=bl,shapes=len(S))
 open('invocation_shape2_freeze.json','w').write(json.dumps(freeze,indent=2));print('FROZEN',freeze['winner'],flush=True)
 # One new conditional split, fixed model; no old panel scored.
 E,bl,N=prep(V,B,F,S,trees,trigger);C=[Counter()for _ in trees]
 for d in V:
  for p,e,w,g,h,b in expression_rows(d,F):
   for j,(mode,tr) in enumerate(trees):
    Z=C[j];Z['all']+=1;Z['target_supported']+=eligible(g,F,G)
    if not d[:p].endswith(trigger) or not h:continue
    c=tr[0] if mode<0 else lookup(tr,abstraction(d[:p],mode));z=max(range(len(S)),key=lambda k:(shapeprob(c,k,len(S)),-k));pred=copy(h,S[z],F.bound)
    Z['offered']+=1;Z['shape_exact']+=S[z]==g;Z['expr_exact']+=pred==d[p:e];v=predict(pred,F,G)
    Z['learned_offered']+=v is not None;end=d.find(bytes([F.marker]),e);target=d[e:end+1] if end>=0 else None
    Z['joint_exact']+=pred==d[p:e] and v is not None and v==target
    if eligible(g,F,G):Z['supported_shape_exact']+=S[z]==g;Z['supported_expr_exact']+=pred==d[p:e];Z['supported_joint_exact']+=pred==d[p:e] and v is not None and v==target
 for j,row in enumerate(arms):
  v=sum(gain(x,row['gate'])for x in E[j]);row['conditional_gain']=v;row['conditional_bpb']=(bl-v)/(N*math.log(2));row['conditional_net']=v-row['wire']*8*math.log(2);row['counts']=dict(C[j]);print('eval',row,flush=True)
 open('invocation_shape2_result.json','w').write(json.dumps(dict(freeze=freeze,conditional_docs=len(V),conditional_bytes=N,base_bpb=bl/(N*math.log(2)),seconds=time.perf_counter()-t),indent=2))
if __name__=='__main__':go()
