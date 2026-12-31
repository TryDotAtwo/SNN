"""Low-bit grouped stochastic attention over raw record tables.
Raw answer-string likelihood; no tagged/SQL/semantic operation supervision.
"""
import math,json,time,hashlib,re,heapq,struct,sys
from collections import Counter,defaultdict
from pathlib import Path,PurePosixPath
import numpy as np
LOG2=math.log(2);ROOT=Path('wikitablequestions_v102_train')
TOK=re.compile(r'\w+',re.UNICODE)
def tokens(b):return frozenset(TOK.findall(b.decode('utf-8','replace').casefold()))
def norm(b):return ' '.join(TOK.findall(b.decode('utf-8','replace').casefold()))
FEATURES=['cell_token_overlap','header_token_overlap','row_token_overlap','column_token_overlap','cell_phrase','header_phrase','first_body','last_body','header_row','first_column','last_column','empty_cell','row_cell_overlap_sum','column_cell_overlap_sum','cell_token_count']
LOCAL=[0,4,8,11,14]
REL=['row','column','equal_raw_normalized']
def source(root=ROOT):
 m=json.loads((root/'manifest.json').read_text());meta={z['path']:z['content_group']for z in m['tables']};raw=(root/'training.tsv').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['train_sha'];D=[];V=[]
 for s in raw.splitlines()[1:]:
  i,q,k,y=s.split(b'\t');p=str(PurePosixPath(k.decode()).with_suffix('.tsv'));g=meta[p];r=(q,p,y,g)
  (V if int.from_bytes(hashlib.sha256(b'wtq-grouped-attention-v1'+g.encode()).digest(),'big')%5==0 else D).append(r)
 return D,V,m
class Table:
 def __init__(self,raw):
  self.rows=[line.split(b'\t')for line in raw.splitlines()];self.R=len(self.rows);self.C=len(self.rows[0]);assert self.R and self.C and all(len(z)==self.C for z in self.rows)
  self.val=[v for r in self.rows for v in r];self.tok=[tokens(v)for v in self.val];self.norm=[norm(v)for v in self.val];self.rt=[frozenset().union(*self.tok[r*self.C:(r+1)*self.C])for r in range(self.R)];self.ct=[frozenset().union(*(self.tok[r*self.C+c]for r in range(self.R)))for c in range(self.C)];d={};self.eq=[d.setdefault(n,len(d))for n in self.norm];self.E=len(d)
 def features(self,q):
  a=tokens(q);s=' '+norm(q)+' ';c=[len(x&a)for x in self.tok];rs=[sum(c[r*self.C:(r+1)*self.C])for r in range(self.R)];cs=[sum(c[r*self.C+j]for r in range(self.R))for j in range(self.C)];r0=[len(x&a)for x in self.rt];c0=[len(x&a)for x in self.ct];ph=[int(bool(x) and (' '+x+' ')in s)for x in self.norm];L=[]
  for r in range(self.R):
   for j in range(self.C):
    i=r*self.C+j;L.append([c[i],c[j],r0[r],c0[j],ph[i],ph[j],int(r==1),int(r==self.R-1 and r>0),int(r==0),int(j==0),int(j==self.C-1),int(not self.val[i]),rs[r],cs[j],len(self.tok[i])])
  return L,a
class Data:
 def __init__(self,D,base,root=ROOT,keep=False):
  self.D=D;Fs=[];Y=[];rows=[];cols=[];eq=[];offset=[0];R=C=E=0;self.qt=[];self.lex=defaultdict(list);self.val=[];self.target=[];cache={};groups=set()
  for i,(q,p,y,g)in enumerate(D):
   if p not in cache:cache[p]=Table((root/p).read_bytes())
   z=cache[p];f,Q=z.features(q);Fs.extend(f);Y.extend(v==y for v in z.val);rows.extend(R+r for r in range(z.R)for c in range(z.C));cols.extend(C+c for r in range(z.R)for c in range(z.C));eq.extend(E+x for x in z.eq);R+=z.R;C+=z.C;E+=z.E;offset.append(offset[-1]+len(z.val));self.qt.append(Q);self.target.append(y);groups.add(g)
   if keep:self.val.append(z.val)
   for w in Q:self.lex[w].append(i)
  self.F=np.asarray(Fs,np.int32);self.Y=np.array(Y,bool);self.groups=[np.array(a,np.int32)for a in (rows,cols,eq)];self.ng=[R,C,E];self.offset=np.array(offset,np.int64);self.idx=self.offset[:-1];self.n=np.diff(self.offset);self.doc=np.repeat(np.arange(len(D),dtype=np.int32),self.n);self.logb=np.array([base.log(y)for y in self.target]);self.cover=np.add.reduceat(self.Y.astype(np.int32),self.idx)>0;self.lex={k:np.array(v,np.int32)for k,v in self.lex.items()};self.meta=dict(docs=len(D),tables=len(groups),cells=len(Y),target_cell_covered=int(self.cover.sum()),max_cells=int(self.n.max()),max_feature=int(self.F.max()))
 def weights(self,score):
  # Arbitrary integer exponent span, positive proper law represented in log domain.
  return score.astype(np.float64)*LOG2
 def doclogsum(self,w):
  mx=np.maximum.reduceat(w,self.idx);x=np.zeros_like(w);good=np.isfinite(mx)
  np.exp(w-mx[self.doc],out=x,where=good[self.doc]);
  with np.errstate(divide='ignore',invalid='ignore'):return np.where(good,mx+np.log(np.add.reduceat(x,self.idx)),-np.inf)
 def start(self,w):return w-self.doclogsum(w)[self.doc]
 def grouplogsum(self,g,w,n):
  mx=np.full(n,-np.inf);np.maximum.at(mx,g,w);z=np.exp(w-mx[g]);return mx+np.log(np.bincount(g,weights=z,minlength=n))
 def step(self,m,w,r):
  g=self.groups[r];s=self.grouplogsum(g,m,self.ng[r]);z=self.grouplogsum(g,w,self.ng[r]);return w+s[g]-z[g]
 def targetp(self,m):return self.doclogsum(np.where(self.Y,m,-np.inf))

class Base:
 def __init__(self,D):
  self.C=defaultdict(Counter)
  for q,p,y,g in D:
   j=256
   for c in tuple(y)+(256,):self.C[j][c]+=1;j=c
  self.P=np.empty((257,257),np.float64)
  for j in range(257):
   c=self.C[j];self.P[j]=np.array([c[k]+.5 for k in range(257)])/(sum(c.values())+128.5)
  self.logP=np.log(self.P);self.cache={}
 def log(self,y):
  if y not in self.cache:
   v=0.;p=256
   for c in tuple(y)+(256,):v+=self.logP[p,c];p=c
   self.cache[y]=v
  return self.cache[y]
 def wire(self):
  out=bytearray(b'WQB1')
  for j in range(257):
   c=self.C[j];out+=struct.pack('<H',len(c))
   for x,n in sorted(c.items()):out+=struct.pack('<HI',x,n)
  return bytes(out)
 def mode(self):
  # Dijkstra over positive costs incl terminal; 257 BOS/byte states plus EOS.
  dist=[math.inf]*258;dist[256]=0.;pred=[None]*258;Q=[(0.,256)]
  while Q:
   x,u=heapq.heappop(Q)
   if x!=dist[u]:continue
   if u==257:break
   for y in range(257):
    v=257 if y==256 else y;z=x-self.logP[u,y]
    if z<dist[v]:dist[v]=z;pred[v]=(u,y);heapq.heappush(Q,(z,v))
  p=257;zs=[]
  while p!=256:
   q,y=pred[p]
   if y!=256:zs.append(y)
   p=q
  return bytes(zs[::-1])
def logmix(logb,p,g):
 if g==0:return float(np.sum(logb,dtype=np.longdouble))
 with np.errstate(divide='ignore'):z=np.logaddexp(logb+math.log1p(-g/256),p+math.log(g/256))
 return float(np.sum(z,dtype=np.longdouble))
def gate(logb,p):
 lo,hi=0,255
 while lo<hi:
  k=(lo+hi)//2
  if logmix(logb,p,k+1)>logmix(logb,p,k):lo=k+1
  else:hi=k
 return lo,logmix(logb,p,lo)
def learn_head(A,indices,deadline):
 th=np.zeros(len(FEATURES),np.int32);s=np.zeros(len(A.Y),np.int32);w=A.weights(s);p=A.targetp(A.start(w));g,ll=gate(A.logb,p);trail=[]
 while time.perf_counter()<deadline:
  improve=False
  for i in indices:
   best=(ll,int(th[i]),g,p)
   for v in range(-7,8):
    if v==th[i] or time.perf_counter()>=deadline:continue
    r=s+(v-th[i])*A.F[:,i];u=A.weights(r);z=A.targetp(A.start(u));h,l=gate(A.logb,z)
    if l>best[0]:best=(l,v,h,z)
   if best[1]!=th[i]:
    s+=(best[1]-th[i])*A.F[:,i];th[i]=best[1];ll,g,p=best[0],best[2],best[3];improve=True;trail.append((i,int(th[i]),g,ll));print('HEAD',i,int(th[i]),g,ll,flush=True)
  if not improve:break
 return th,trail
class Programs:
 def __init__(self,A,heads):self.A=A;self.heads=[np.asarray(x,np.int32)for x in heads];self.w=[A.weights(A.F@x)for x in self.heads];self.P={}
 def mass(self,u):
  m=self.A.start(self.w[u[0]])
  for r,h in u[1:]:m=self.A.step(m,self.w[h],r)
  return m
 def prob(self,u):
  if u not in self.P:self.P[u]=self.A.targetp(self.mass(u))
  return self.P[u]
def matrix(A,P,programs):
 with np.errstate(divide='ignore'):L=np.column_stack([A.logb]+[P.prob(u)for u in programs])
 z=L.max(axis=1);return np.exp(L-z[:,None]),z

def obj(M,z,k):
 s=M@np.asarray(k,np.float64)/256
 if np.any(s<=0):return -math.inf
 return float(np.sum(np.log(s)+z,dtype=np.longdouble))
def trans(M,z,k,i,j):
 # Concavity along finite integer transfer; all other tickets fixed.
 if k[i]==0:return 0,obj(M,z,k)
 lo,hi=0,int(k[i]);s=M@np.asarray(k,np.float64)/256;d=(M[:,j]-M[:,i])/256
 def f(a):
  p=s+a*d
  if np.any(p<=0):return -math.inf
  return float(np.sum(np.log(p)+z,dtype=np.longdouble))
 while lo<hi:
  a=(lo+hi)//2
  if f(a+1)>f(a):lo=a+1
  else:hi=a
 return lo,f(lo)
def fitmix(M,z,k,deadline):
 k=np.array(k,np.int32);ll=obj(M,z,k)
 while time.perf_counter()<deadline:
  best=(ll,0,0,0)
  for i in range(len(k)):
   if not k[i]:continue
   for j in range(len(k)):
    if i==j:continue
    a,v=trans(M,z,k,i,j)
    if v>best[0]:best=(v,i,j,a)
  if not best[3]:break
  ll,i,j,a=best;k[i]-=a;k[j]+=a
 return k,ll

def pw(u):return bytes([u[0],len(u)-1])+bytes(r*2+h for r,h in u[1:])
def wire(heads,programs,k,features):
 b=bytearray(b'WGA1');b+=bytes([len(heads),len(FEATURES)]);flat=[int(x)+7 for h in heads for x in h];flat+=([0]if len(flat)%2 else []);b+=bytes(flat[i]|(flat[i+1]<<4)for i in range(0,len(flat),2));b+=bytes([len(programs)]);b+=struct.pack('<H',int(k[0]));
 for u,v in zip(programs,k[1:]):b+=pw(u)+struct.pack('<H',int(v))
 b+=struct.pack('<I',len(features))
 for w,j,s in features:
  raw=w.encode();b+=struct.pack('<H',len(raw))+raw+bytes([j,1 if s>0 else 0])
 return bytes(b)
def program_search(A,P,heads,programs,k,deadline):
 programs=list(programs);M,z=matrix(A,P,programs);k,ll=fitmix(M,z,k,deadline);trail=[]
 while time.perf_counter()<deadline and len(programs)<255:
  W=len(wire(heads,programs,k,[]));best=None;candidates=set()
  for u in programs:
   for r in range(len(REL)):
    for h in range(len(heads)):
     if len(u)>1 and u[-1]==(r,h):continue
     v=u+((r,h),)
     if v not in programs:candidates.add(v)
  for u in sorted(candidates):
   if time.perf_counter()>=deadline:break
   pp=programs+[u];N,x=matrix(A,P,pp);q=np.r_[k,0];q,ll2=fitmix(N,x,q,deadline);delta=len(wire(heads,pp,q,[]))-W;gain=ll2-ll-delta*8*LOG2
   if q[-1] and gain>0 and(best is None or gain>best[0]):best=(gain,u,q,ll2,delta)
  if best is None:break
  gain,u,k,ll,delta=best;programs.append(u);trail.append(dict(program=u,weights=k.tolist(),ll=ll,net=gain));print('PROGRAM',trail[-1],flush=True)
 return programs,k,ll,trail

def lexical(A,P,heads,programs,k,deadline):
 # Drop zero components before learned lexical prior, otherwise a multiplicative
 # gate cannot enable them and their wire is wasted.
 keep=[i for i in range(len(k))if k[i]>0 or i==0];assert keep[0]==0
 programs=[programs[i-1]for i in keep[1:]];k=np.array(k)[keep];assert k[0]>0
 M,z=matrix(A,P,programs);L=np.tile(np.log(np.maximum(k,1e-300)),(len(A.D),1));F=[];seen=set();trail=[]
 def calc(I=None):
  x=L if I is None else L[I];a=np.exp(x-x.max(axis=1,keepdims=True));a/=a.sum(axis=1,keepdims=True);B=M if I is None else M[I];s=(a*B).sum(axis=1);return a,a*B/s[:,None]
 pi,post=calc();R=[(w,I)for w,I in A.lex.items()if len(I)>8*(len(w.encode())+4)]
 while time.perf_counter()<deadline:
  best=None
  for w,I in R:
   if time.perf_counter()>=deadline:break
   for sign in (-1,1):
    a=2.**sign-1.;x=np.log1p(a*post[I])-np.log1p(a*pi[I]);G=x.sum(axis=0);cost=(len(w.encode())+4)*8*LOG2
    for j in np.argsort(G)[::-1]:
     gain=float(G[j])-cost
     if gain<=0:break
     if (w,int(j))not in seen and (best is None or gain>best[0]):best=(gain,w,I,int(j),sign)
  if best is None:break
  gain,w,I,j,s=best;seen.add((w,j));F.append((w,j,s));L[I,j]+=s*LOG2;pi[I],post[I]=calc(I);trail.append(dict(word=w,component=j,weight=s,net=gain));print('LEX',trail[-1],flush=True)
 return programs,k,F,trail

def prior(A,k,F):
 L=np.tile(np.log(np.maximum(k,1e-300)),(len(A.D),1));
 for w,j,s in F:
  if w in A.lex:L[A.lex[w],j]+=s*LOG2
 a=np.exp(L-L.max(axis=1,keepdims=True));a/=a.sum(axis=1,keepdims=True);return a

def metrics(A,B,P,programs,k,F,full=False):
 a=prior(A,k,F);M,z=matrix(A,P,programs);ll=float(np.sum(np.log((a*M).sum(axis=1))+z,dtype=np.longdouble));out=dict(nll=-ll,mean_bits=-ll/len(A.D)/LOG2,covered=int(A.cover.sum()))
 if full:
  m=np.zeros(len(A.Y));for_dummy=0
  for j,u in enumerate(programs):m+=np.exp(P.mass(u))*a[A.doc,j+1]
  c=Counter();mode=B.mode()
  for i,X in enumerate(A.val):
   v=defaultdict(float)
   for y,p in zip(X,m[A.offset[i]:A.offset[i+1]]):v[y]+=p
   y0=max(v,key=v.get);c['native_modal_exact']+=y0==A.target[i];v.setdefault(mode,0.);b0=a[i,0];pred=max(v,key=lambda y:v[y]+b0*math.exp(B.log(y)));c['full_modal_exact']+=pred==A.target[i];c['all']+=1;c['covered_modal_exact']+=bool(A.cover[i] and pred==A.target[i]);c['modal_full_base']+=pred==mode
  out['counts']=dict(c)
 return out

def go():
 t=time.perf_counter();D,V,m=source();B=Base(D);A=Data(D,B);base=B.wire();Path('wtq_grouped_base.bin').write_bytes(base);G=sorted(set(r[3]for r in D));H=sorted(set(r[3]for r in V));assert not set(G)&set(H)
 split=dict(fit=A.meta,fit_group_sha=hashlib.sha256(''.join(G).encode()).hexdigest(),conditional_docs=len(V),conditional_groups=len(H),conditional_group_sha=hashlib.sha256(''.join(H).encode()).hexdigest(),base_wire=len(base),train_sha=m['train_sha'],prep_seconds=time.perf_counter()-t);Path('wtq_grouped_split.json').write_text(json.dumps(split,indent=2));print('SPLIT',split,flush=True)
 # Fit strong full and local raw evidence heads before looking at inner test.
 t0=time.perf_counter();h0,T0=learn_head(A,LOCAL,t0+90);h1,T1=learn_head(A,range(len(FEATURES)),time.perf_counter()+90);heads=[h0,h1];P=Programs(A,heads);programs=[(0,),(1,)];M,z=matrix(A,P,programs);k,ll=fitmix(M,z,[256,0,0],time.perf_counter()+30);print('DIRECT',k,ll,flush=True)
 p0,k0,F0,L0=lexical(A,P,heads,programs,k,time.perf_counter()+90);p1,k1,_,T=program_search(A,P,heads,programs,k,time.perf_counter()+120);p1,k1,F1,L1=lexical(A,P,heads,p1,k1,time.perf_counter()+90)
 arms=[]
 for name,pp,kk,ff in [('direct',p0,k0,F0),('relation',p1,k1,F1)]:
  w=wire(heads,pp,kk,ff);Path('wtq_grouped_'+name+'.bin').write_bytes(w);fit=metrics(A,B,P,pp,kk,ff);r=dict(name=name,programs=pp,k=kk.tolist(),features=ff,wire=len(w),sha=hashlib.sha256(w).hexdigest(),fit=fit,priced=fit['nll']+len(w)*8*LOG2);arms.append(r);print('FIT',r,flush=True)
 freeze=dict(arms=arms,heads=[x.tolist()for x in heads],head_traces=[T0,T1],program_trace=T,lex_traces=[L0,L1],split=split,fit_seconds=time.perf_counter()-t);Path('wtq_grouped_freeze.json').write_text(json.dumps(freeze,indent=2));print('FROZEN',[(a['name'],a['wire'],a['fit'])for a in arms],flush=True)
 # One new internal table-disjoint diagnostic after both frozen. Official heldout unopened.
 C=Data(V,B,keep=True);Q=Programs(C,heads)
 for arm,(pp,kk,ff) in zip(arms,[(p0,k0,F0),(p1,k1,F1)]):arm['conditional']=metrics(C,B,Q,pp,kk,ff,True)
 out=dict(freeze=freeze,conditional=C.meta,seconds=time.perf_counter()-t,scope='official TRAIN content-group split; raw answer exact modal, no official heldout table or semantic parser')
 Path('wtq_grouped_result.json').write_text(json.dumps(out,indent=2));print('RESULT',[(a['name'],a['conditional'])for a in arms],flush=True)
if __name__=='__main__':go()
