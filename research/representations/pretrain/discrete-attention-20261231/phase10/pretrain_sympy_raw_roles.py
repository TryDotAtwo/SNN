"""CPU reference: infer raw call and return role pairs by evidence on complete TRAIN UTF-8 documents.
No AST, builtin bracket names, external annotations, target answer or evaluation partition enters fitting.
"""
import collections,math,numpy as np,base64,json,hashlib,time
from pretrain_pushdown_raw import logcode
def raw(path):
 x=json.load(open(path));return [base64.b64decode(d,validate=True) for d in x['docs_base64']]
def gamma(ns):return 1+2*np.floor(np.log2(1+ns)).astype(np.int64)
def seq_evidence(s,doc):
 if len(s)<2:return 0.
 # Global cumulative pre-index shifted by a jump larger than the whole projected walk at every document ID: prefix minima restart at true document boundary.
 signs=s.astype(np.int64)*2-1;pre=np.cumsum(signs)-signs-np.asarray(doc,dtype=np.int64)*(len(s)+1)
 empty=(pre==np.minimum.accumulate(pre));s0=int((s&empty).sum());f0=int(empty.sum())-s0;s1=int(s.sum())-s0;f1=len(s)-f0-s0-s1
 if s0*(s1+f1)<=s1*(s0+f0):return 0.
 return logcode(f0,s0)+logcode(f1,s1)-logcode(f0+f1,s0+s1)
def extracts(ds):
 R=np.frombuffer(b''.join(ds),dtype=np.uint8);Doc=np.repeat(np.arange(len(ds),dtype=np.int32),list(map(len,ds)));freq=np.zeros((len(ds),256),np.int32)
 for i,d in enumerate(ds):freq[i]=np.bincount(np.frombuffer(d,dtype=np.uint8),minlength=256)
 alpha=list(np.flatnonzero(freq.sum(0)));orig=gamma(freq).sum(0);P={v:np.flatnonzero(R==v) for v in alpha}
 return R,Doc,freq,alpha,orig,P
def proposals(ds):
 R,Doc,freq,alpha,orig,P=extracts(ds);m=len(ds)-1;rr=[];passed=0;allpairs=0
 # Count edit proposition: the univariate per-doc counts compress by coding their signed difference via zigzag+gamma. This is a proposal filter, not theorem about syntax.
 for ix,u in enumerate(alpha):
  for v in alpha[ix+1:]:
   allpairs+=1;diff=freq[:,v]-freq[:,u];z=np.where(diff>=0,2*diff,-2*diff-1);r=np.where(diff<=0,-2*diff,2*diff-1)
   c=max(int(orig[v]-gamma(z).sum()),int(orig[u]-gamma(r).sum()))
   if c<=16:continue # dependency identity pair costs 2 literal bytes in this proposal code
   passed+=1;pos=np.sort(np.r_[P[u],P[v]]);opens=R[pos]==u;ids=Doc[pos];rev=m-ids[::-1]
   for s,a,b in [(opens,u,v),(~opens,v,u)]:
    g=seq_evidence(s,ids)+seq_evidence(~s[::-1],rev)
    if g>0:rr.append((g,int(a),int(b),c))
 used=set();q=[];gains=[]
 for g,a,b,c in sorted(rr,reverse=True):
  if a not in used and b not in used:used.update((a,b));q.append((a,b));gains.append((g,c))
 return q,dict(alpha=len(alpha),all_pairs=allpairs,counts_passed=passed,oriented_positive=len(rr),gains=gains)

def sources(ds,q):
 R,Doc,freq,alpha,orig,P=extracts(ds);starts=np.r_[0,np.cumsum(list(map(len,ds)))[:-1]].astype(np.int64);prev=np.empty(len(R),np.int16);prev[0]=256;prev[1:]=R[:-1];prev[starts]=256
 f=np.bincount(prev.astype(np.int64)*256+R,minlength=257*256).reshape(257,256);un=(f.sum(0)+.5)/(len(R)+128);n=f.sum(1);k=(f!=0).sum(1);den=n+k
 B=np.tile(un,(257,1));live=den>0;B[live]=(f[live]+k[live,None]*un)/den[live,None]
 tag=np.zeros(256,dtype=np.int16);target=np.zeros(256,dtype=np.uint8)
 for j,(a,b) in enumerate(q):tag[a]=j+1;tag[b]=-(j+1);target[a]=b
 ix=np.flatnonzero(tag[R]);Y=R[ix];return B,Y,Doc[ix],prev[ix],tag[Y],target
def best_rate(n,hp):
 if not n or not len(hp):return (0,0.)
 r=1./hp-1.;miss=n-len(hp)
 if r.sum()<=miss:return (0,0.)
 a=0;b=255
 while a<b:
  j=(a+b)//2
  if miss*math.log1p(-1/(256-j))+np.log1p(r/(256+j*r)).sum()>0:a=j+1
  else:b=j
 return a,float(miss*math.log1p(-a/256)+np.log1p((a/256)*r).sum())
def evaluate(pre,ps,mask):
 B,A,D,H,T,target=pre;ab=np.abs(T);live=((mask>>(ab-1))&1)!=0
 y=A[live];doc=D[live];prev=H[live];t=T[live];n=len(t);push=t>0;step=2*push.astype(np.int64)-1;predepth=np.cumsum(step)-step-doc.astype(np.int64)*(n+1);dep=predepth-np.minimum.accumulate(predepth);pos=np.arange(n,dtype=np.int64);posclose=pos[(~push)&(dep>0)]
 key=doc.astype(np.int64)*(int(dep.max())+2)+np.where(push,dep,dep-1);order=np.argsort(key,kind='stable');isopen=push[order];idx=np.maximum.accumulate(np.where(isopen,pos,-1));rank=np.empty(n,dtype=np.int64);rank[order]=pos
 opens=order[idx[rank[posclose]]]
 if len(opens):
  assert np.all(push[opens]) and np.all(doc[opens]==doc[posclose]) and np.all(dep[opens]+1==dep[posclose])
 sticky=np.maximum.accumulate(np.where(push,pos,-1));st=np.flatnonzero(~push);ss=sticky[st];ex=ss>=0;st=st[ex];ss=ss[ex];ex=doc[st]==doc[ss];st,ss=st[ex],ss[ex]
 cc=st[ss+1==st];cs=ss[ss+1==st]
 den=B[:,[b for a,b in ps]].sum(1);by_mode={}
 for mode,cl,op in [('stack',posclose,opens),('clear',cc,cs),('sticky',st,ss)]:
  ok=target[y[op]]==y[cl];hits=cl[ok];hp=B[prev[hits],y[hits]]/den[prev[hits]];tick,ll=best_rate(len(cl),hp);wire=(b'RTS1'+bytes([('stack','clear','sticky').index(mode),tick,len(ps)])+bytes(c for p in ps for c in p)) if tick else b''
  by_mode[mode]=dict(tick=tick,ll_gain=ll,wire=wire.hex(),wire_bytes=len(wire),net=ll-8*math.log(2)*len(wire),events=len(cl),match=len(hits))
 return dict(by_mode=by_mode,complete_underflows=int(np.count_nonzero((~push)&(dep==0))),max_depth=int(max(dep.max(),int((dep+step).max()))))
def fit_all(ds,q):
 pre=sources(ds,q);out={};t0=time.perf_counter()
 for mask in range(1,1<<len(q)):
  ps=[p for i,p in enumerate(q) if mask>>i&1]
  if len(ps)<2:continue # only one possible return type: all likelihood ratios exactly one
  out[mask]=evaluate(pre,ps,mask)
 raw={mode:max(out,key=lambda m:out[m]['by_mode'][mode]['net']) for mode in ('stack','clear','sticky')}
 def genuine(m):
  z=out[m]['by_mode'];return z['stack']['net']-max(0.,z['clear']['net'],z['sticky']['net'])
 g=max(out,key=genuine)
 return dict(seconds=time.perf_counter()-t0,candidate_subsets=len(out),raw_best={mode:dict(mask=m,pairs=[p for i,p in enumerate(q) if m>>i&1],record=out[m]) for mode,m in raw.items()},last_register_advantage_selection=dict(mask=g,pairs=[p for i,p in enumerate(q) if g>>i&1],gain_nats=genuine(g),record=out[g]),all_summaries={m:[z['by_mode'][x]['net'] for x in ('stack','clear','sticky')] for m,z in out.items()})
