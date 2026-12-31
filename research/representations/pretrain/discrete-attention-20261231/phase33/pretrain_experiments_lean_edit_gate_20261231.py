"""Raw source predictive-state gate tree, exact full priced raw acceptance, FIT only.
Candidate generation uses causal suffix-state confidence and EM weighted convex mixtures;
no source/target labels, theorem/tactic features, or target-specific mask.
"""
import edit_fit as E
import numpy as np,collections,math,struct,time,json,copy,sys,resource
from fractions import Fraction as F
from pathlib import Path
R=E.ROOT
FEATURES=('matched_source_suffix_length','successor_occurrences','distinct_successor_symbols','largest_successor_occurrence')
def suffix_source(x):
 x=x+b'\xfe';nxt=[{}];link=[-1];L=[0];occ=[0];last=0
 for c in x:
  u=len(nxt);nxt.append({});link.append(0);L.append(L[last]+1);occ.append(1);p=last
  while p>=0 and c not in nxt[p]:nxt[p][c]=u;p=link[p]
  if p>=0:
   q=nxt[p][c]
   if L[p]+1==L[q]:link[u]=q
   else:
    z=len(nxt);nxt.append(nxt[q].copy());link.append(link[q]);L.append(L[p]+1);occ.append(0)
    while p>=0 and nxt[p].get(c)==q:nxt[p][c]=z;p=link[p]
    link[q]=link[u]=z
  last=u
 for u in sorted(range(1,len(nxt)),key=lambda u:L[u],reverse=True):occ[link[u]]+=occ[u]
 return nxt,link,L,occ
class Source:
 def __init__(self,x):
  self.nxt,self.link,self.L,self.occ=suffix_source(x);self.state=self.size=0
 def info(self):
  n,l,L,o=self.nxt,self.link,self.L,self.occ;u=self.state
  while u and not n[u]:u=l[u]
  c={b:o[v]for b,v in n[u].items()};k=sum(c.values());assert k>0
  return (min(self.size,L[u]),k,len(c),max(c.values())),c
 def observe(self,c):
  n,l,L,o=self.nxt,self.link,self.L,self.occ
  while self.state and c not in n[self.state]:self.state=l[self.state];self.size=min(self.size,L[self.state])
  if c in n[self.state]:self.state=n[self.state][c];self.size+=1
  else:self.state=self.size=0
def uleb(x):
 assert x>=0;a=bytearray()
 while x>=128:a.append((x&127)|128);x>>=7
 a.append(x);return bytes(a)
def treewire(t):
 if len(t)==1:return bytes([0,t[0]])
 f,k,l,r=t;return bytes([f+1])+uleb(k)+treewire(l)+treewire(r)
def readtree(b,p=0):
 a=b[p];p+=1
 if a==0:return [b[p]],p+1
 assert 1<=a<=len(FEATURES);k=0;j=0
 while True:
  v=b[p];p+=1;k|=(v&127)<<j
  if v<128:break
  j+=7
 l,p=readtree(b,p);r,p=readtree(b,p);return [a-1,k,l,r],p
def readwire(p):
 b=p[:4]
 if b==b'RLP1':
  alpha,beta=p[4:6];n=struct.unpack_from('<I',p,6)[0];lit=p[10:];assert len(lit)==n
  return [alpha],beta,lit
 if b==b'RGT1':
  beta=p[4];n=struct.unpack_from('<I',p,5)[0];lit=p[9:9+n];t,z=readtree(p,9+n);assert z==len(p);return t,beta,lit
 raise ValueError('wire')
def wire(t,beta,lit):
 if len(t)==1:return b'RLP1'+bytes([t[0],beta])+struct.pack('<I',len(lit))+lit
 return b'RGT1'+bytes([beta])+struct.pack('<I',len(lit))+lit+treewire(t)
def gate(t,x):
 while len(t)>1:t=t[2]if x[t[0]]<t[1]else t[3]
 return int(t[0])
def leaves(t,X,ids=None,path=()):
 if ids is None:ids=np.arange(len(X))
 if len(t)==1:yield (path,ids,t[0]);return
 f,k,l,r=t;mask=X[ids,f]<k
 yield from leaves(l,X,ids[mask],path+(2,));yield from leaves(r,X,ids[~mask],path+(3,))
def replace(t,path,v):
 if not path:return v
 out=t.copy();out[path[0]]=replace(out[path[0]],path[1:],v);return out
def assign(t,X):
 g=np.empty(len(X),np.uint16)
 for _,ix,k in leaves(t,X):g[ix]=k
 return g
class Fit:
 def __init__(self,data,provider):
  self.data=data;self.t,self.beta,self.lit=readwire(provider);self.g=F(self.beta,256)
  st=time.perf_counter();X=[];H=[];K=[];B=[];self.docs=[];self.ix=[];self.match=[]
  offset=0
  for i,(d,m)in enumerate(zip(data.D,data.slen)):
   m=int(m);src=Source(d[:m]);y=d[m+1:];pos=int(data.off[i])+m+1
   for c,n in zip(y,data.bn[pos:pos+len(y)]):
    x,S=src.info();X.append(x);H.append(S.get(c,0));K.append(x[1]);B.append(int(n));src.observe(c)
   self.docs.append((offset,offset+len(y),pos));self.match.append(y==self.lit);offset+=len(y)
  self.X=np.array(X,np.int32);self.H=H;self.K=K;self.B=B
  self.r=np.asarray(H,np.float64)*(2.**64)/(np.asarray(K,np.float64)*np.asarray(B,np.float64))
  # Source numerator ratio factors independent of learned gate.
  self.base_den=[k*b for k,b in zip(K,B)];self.copy_num=[h<<64 for h in H]
  self.C=np.log2(1+self.r) # optional diagnostic, never used by proposal
  self.cached_factors=0;self.prep=time.perf_counter()-st
 def score(self,t,beta=None):
  beta=self.beta if beta is None else beta;h=F(beta,256);d=self.data;g=assign(t,self.X).tolist()
  p=wire(t,beta,self.lit);cp=E.full(d.base,p);z=E.copy_score(d.rawscore);eta=[];logs=[]
  for i,(a,b,_)in enumerate(self.docs):
   n=[];k=[]
   for u in range(a,b):
    c=g[u];v=c*self.copy_num[u]+(256-c)*self.base_den[u];w=256*self.base_den[u]
    q=math.gcd(v,w);n.append(v//q);k.append(w//q)
   r=F(math.prod(n),math.prod(k));local=(1-h)*r
   rr=local+h/d.B[i] if self.match[i]else local;E.factor(z,rr)
   eta.append(float(local/rr));logs.append(math.log(r.numerator)-math.log(r.denominator))
  return dict(cp=cp,raw=z,score=E.priced(z,len(cp)),eta=np.array(eta),local_log=np.array(logs),tree=t,beta=beta)
 def gate_beta(self,cur):
  l=np.full(len(self.docs),-math.inf)
  m=np.array(self.match,dtype=bool);l[m]=-self.data.logB[m]-cur['local_log'][m]
  return E.bestgate(l)
 def selector(self,t,cur,cap):
  # Each local case uses same fixed positive affine probability law. Its complete
  # event branch responsibility is a surrogate only; exact full comparator follows.
  eta=np.empty(len(self.X),np.float64)
  for a,(u,v,_)in zip(cur['eta'],self.docs):eta[u:v]=a
  best=None;best_value=0.;evaluated=0
  for path,ix,oldg in leaves(t,self.X):
   if not ix.size:continue
   # Shared grid [0,255], 256 is prohibited for positive fallback.
   r=self.r[ix];w=eta[ix]
   value=np.empty(256)
   logs=np.empty((256,len(ix)),np.float64)
   for h in range(256):
    a=h/256
    logs[h]=np.log2(1+a*(r-1))*w;value[h]=logs[h].sum()
   g=int(np.argmax(value));old=value[oldg];gnew=replace(t,path,[g]);dv=value[g]-old-8*(len(wire(gnew,cur['beta'],self.lit))-len(wire(t,cur['beta'],self.lit)))
   if dv>best_value:best_value=dv;best=(gnew,path,'leaf',dv)
   for f in range(self.X.shape[1]):
    u,i=np.unique(self.X[ix,f],return_inverse=True)
    if len(u)<2:continue
    A=np.empty((len(u),256),np.float64)
    for h in range(256):A[:,h]=np.bincount(i,weights=logs[h],minlength=len(u))
    P=np.cumsum(A,axis=0)[:-1];S=A.sum(axis=0)[None,:]-P
    lg=np.argmax(P,axis=1);rg=np.argmax(S,axis=1)
    for j,k in enumerate(u[1:]):
     evaluated+=1;k=int(k);v=[f,k,[int(lg[j])],[int(rg[j])]]
     nt=replace(t,path,v);nb=len(E.full(self.data.base,wire(nt,cur['beta'],self.lit)))
     if nb>cap:continue
     gain=P[j,lg[j]]+S[j,rg[j]]-old-8*(nb-len(cur['cp']))
     if gain>best_value:best_value=float(gain);best=(nt,path,'split',float(gain))
  return best,evaluated
 def weights(self,cur):
  z=np.ones(len(self.data.raw),np.float64);g=assign(cur['tree'],self.X)/256
  s=(1-g)/(1-g+g*self.r)
  for a,(u,v,p)in zip(cur['eta'],self.docs):z[p:p+v-u]=a*s[u:v]
  return z
 def fit(self,seconds,cap):
  st=time.perf_counter();cur=self.score(self.t);assert E.full(self.data.base,wire(self.t,self.beta,self.lit))==cur['cp']
  hist=[];stop='wall'
  while time.perf_counter()-st<seconds:
   t=time.perf_counter();p,n=self.selector(cur['tree'],cur,cap);select=time.perf_counter()-t
   if p is None:stop='no priced surrogate improvement';break
   new,path,kind,gain=p;t=time.perf_counter();v=self.score(new,cur['beta']);score=time.perf_counter()-t
   q=E.Q.cmp(v['score'],cur['score']);h=dict(step=len(hist)+1,path=path,kind=kind,proposal_gain=gain,candidates=n,sign=q,wire=len(v['cp']),raw=v['raw'].bits(),paid=v['score'].bits(),select=select,score=score,wall=time.perf_counter()-st)
   print(json.dumps(h),flush=True);hist.append(h);E.Q.LOGCACHE.clear()
   if q<=0:stop='exact nonimprovement';break
   cur=v
  # One exact priced full literal gate coordinate after structural closure, no refit to any holdout.
  beta=self.gate_beta(cur)
  if beta!=cur['beta']:
   v=self.score(cur['tree'],beta);q=E.Q.cmp(v['score'],cur['score'])
   hist.append(dict(kind='literal_gate',sign=q,before=cur['beta'],after=beta,wire=len(v['cp']),raw=v['raw'].bits(),paid=v['score'].bits()))
   if q>0:cur=v
  p=wire(cur['tree'],cur['beta'],self.lit);assert readwire(p)==(cur['tree'],cur['beta'],self.lit)
  (R/'gated_source.bin').write_bytes(cur['cp']);(R/'gated_source.provider').write_bytes(p)
  w=self.weights(cur);assert np.min(w)>=0 and np.max(w)<=1;np.save(R/'gated_weights.npy',w)
  result=dict(kind='FIT',features=FEATURES,tree=cur['tree'],beta=cur['beta'],n_leaves=sum(1 for _ in leaves(cur['tree'],self.X)),wire=len(cur['cp']),provider_wire=len(p),raw=cur['raw'].bits(),paid=cur['score'].bits(),stop=stop,prep=self.prep,wall=time.perf_counter()-st,history=hist,sha256=E.sha(cur['cp']),peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  (R/'gated_source.json').write_text(json.dumps(result));print(json.dumps(result),flush=True)
  return cur
if __name__=='__main__':
 data=E.Data((R/'shared_base/base.bin').read_bytes());p=(R/'retrieval.bin').read_bytes()[12+len(data.base):];fit=Fit(data,p);init=fit.score(fit.t)
 # Independent exact match to already frozen RLP ratio/score.
 print(json.dumps(dict(kind='INIT',prep=fit.prep,base_prep=data.prep_sec,wire=len(init['cp']),raw=init['raw'].bits(),paid=init['score'].bits(),sha=E.sha(init['cp']))),flush=True)
 fit.fit(float(sys.argv[1]),E.CAP)

