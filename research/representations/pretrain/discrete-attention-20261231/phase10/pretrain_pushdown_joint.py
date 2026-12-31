"""Raw pushdown operation induction: causal finite readout, charged program, stack vs register.
Native emit-top and literal gates are fitted to all raw labels; no gold calls/returns supplied.
"""
import math,itertools,collections,struct,time
import numpy as np
from pretrain_pushdown_raw import RawBase,Native,propose,logcode
MOD=('stack','clear','sticky')
def prefixes(qs):return [tuple(qs[:k]) for k in range(len(qs)+1)]
def interaction(ds,pair1,pair2):
 U=dict((pair1,pair2));V=set(U.values());K=list(U);win=lose=0
 # Can a joint stack disambiguate actually observed competing closes when both types outstanding?
 for d in ds:
  s=[];c=collections.Counter()
  for x in d:
   if x in U:s.append(U[x]);c[U[x]]+=1
   elif x in V:
    if c[pair1[1]] and c[pair2[1]]:
     if x==s[-1]:win+=1
     else:lose+=1
    if s:c[s.pop()]-=1
 if win<=lose:return 0.
 return (win+lose)*math.log(2)+logcode(win,lose)
def groups(ds,qs):
 # Data-derived groups allow focused nesting to be learned without forcing all higher-scoring pairs.
 # Each dendrogram union is a proposal, NOT an exclusion proof.
 H=set(prefixes(qs))|{(p,) for p in qs};C={q:frozenset([q]) for q in qs}
 E=sorted(((interaction(ds,a,b),a,b) for a,b in itertools.combinations(qs,2)),reverse=True)
 for score,a,b in E:
  if score<=0:break
  if C[a]==C[b]:continue
  joined=C[a]|C[b]
  for p in joined:C[p]=joined
  H.add(tuple(sorted(joined)))
 return sorted(set(tuple(sorted(v)) for v in H),key=lambda x:(len(x),x))
def preq_profile(ds,K,suffix,prequential,bg=None):
 from pretrain_raw_parametric_retrieval_eval import bgorder
 if prequential:bg={(): (0,0,collections.Counter())}
 flat=[];memo={}
 for d in ds:
  m=RawBase(bg,K,suffix);m.memo=memo
  for x in d:
   p=m.ordinary();flat.append(math.exp(m.C.logp(x,math.log(p[x]))));m.observe(x,p)
  if prequential:
   for h,(_,_,c) in bgorder([d],K).items():
    old=bg[h][2] if h in bg else collections.Counter();old.update(c);bg[h]=(sum(old.values()),len(old),old)
   memo={}
 return np.array(flat)
def states(ds,pairs,mode):
 U=dict(pairs);V=set(U.values());N=sum(map(len,ds));z=np.empty(N,np.uint8);top=np.empty(N,np.int16);i=0;peak=0
 for d in ds:
  n=Native(pairs,mode,0.);last=3
  for x in d:
   v=n.top();z[i]=2*last+(v<0);top[i]=v;n.update(x);last=1 if x in U else 2 if x in V else 0;i+=1
  peak=max(peak,n.depth)
 return z,top,peak
def best(N,p):
 """Exact optimal 8-bit mixture tick on finite grid in real arithmetic by concavity."""
 nh=len(p);miss=N-nh
 if nh==0:return 0.,0
 r=1/p-1;w=float(r.sum())-miss
 if w<=0:return 0.,0
 l=0;e=255
 while l<e:
  j=(l+e)//2;d=miss*math.log1p(-1/(256-j))+float(np.log1p(r/(256+j*r)).sum())
  if d>0:l=j+1
  else:e=j
 return float(np.log1p(l*r/256).sum())+miss*math.log1p(-l/256),l
def wire(pairs,mode,rows):
 if not rows:return b''
 out=bytearray(b'SP2'+bytes([MOD.index(mode),len(pairs),len(rows)]))
 for p in pairs:out.extend(p)
 for z,(t,j) in sorted(rows.items()):
  out.extend([z,0 if t<0 else 1,j])
  if t>=0:out.append(t)
 return bytes(out)
def un(w):
 if not w:return (),'stack',{}
 if w[:3]!=b'SP2' or len(w)<6 or w[3]>2:raise ValueError('header')
 K,n=w[4:6];p=6+2*K;ps=list(zip(w[6:p:2],w[7:p:2]));rows={}
 if len(set(w[6:p]))!=2*K:raise ValueError('pairs')
 for _ in range(n):
  z,t,j=w[p:p+3];p+=3
  if z>7 or t>1 or not j or z in rows:raise ValueError('row')
  y=w[p] if t else -1;p+=t
  if y<0 and z%2:raise ValueError('undefined top')
  rows[z]=y,j
 if p!=len(w):raise ValueError('size')
 return ps,MOD[w[3]],rows
def learn(docs,p,sets):
 x=np.frombuffer(b''.join(docs),dtype=np.uint8);wins={};logs={};cost=8*math.log(2)
 for mode in MOD:
  winner=(0.,b'',0.,0);cnt=0
  for ps in sets:
   z,top,peak=states(docs,ps,mode);rows={};total=0.
   for group in np.unique(z):
    ix=np.flatnonzero(z==group);yy=x[ix];px=p[ix];N=len(ix);values=np.unique(yy)
    bestnet=(0.,-1,0,0.)
    if not group%2:
     g,j=best(N,px[yy==top[ix]]);bestnet=max(bestnet,(g-3*cost,-1,j,g))
    for v in values:
     g,j=best(N,px[yy==v]);bestnet=max(bestnet,(g-4*cost,int(v),j,g))
    if bestnet[0]>0:
     _,v,j,g=bestnet;rows[int(group)]=(v,j);total+=g
   w=wire(ps,mode,rows);net=total-len(w)*cost
   if net>winner[0]:winner=net,w,total,peak
   cnt+=1
  wins[mode]=winner[1].hex();logs[mode]=dict(net_nats=winner[0],raw_gain_nats=winner[2],bytes=len(winner[1]),peak=winner[3],candidates=cnt)
 return wins,logs
class Head:
 def __init__(self,w):
  ps,m,self.rows=un(w);self.s=Native(ps,m,0.);self.last=3
 def decision(self):
  top=self.s.top();r=self.rows.get(2*self.last+(top<0))
  if r is None:return -1,0.
  t,j=r;return (top if t<0 else t),j/256
 def observe(self,b):
  self.s.update(b);self.last=1 if b in self.s.U else 2 if b in self.s.V else 0
 def vec(self,p):
  t,r=self.decision()
  if t<0:return p
  q=(1-r)*p;q[t]+=r;return q
def fit(docs,bg,K,suffix,prequential=True):
 t=time.perf_counter();q=propose(docs);families=groups(docs,q);tp=time.perf_counter()-t;p=preq_profile(docs,K,suffix,prequential,bg);tb=time.perf_counter()-t-tp
 w,a=learn(docs,p,families)
 return dict(wires=w,fit=a,proposal=q,families=len(families),bytes=len(p),base_ll=float(np.log(p).sum()),proposal_s=tp,profile_s=tb,fit_s=time.perf_counter()-t-tp-tb,prequential=prequential)
def test(docs,bg,K,suffix,wires):
 raw=b''.join(docs);p=preq_profile(docs,K,suffix,False,bg);ll=float(np.log(p).sum());out={}
 for mode,w in wires.items():
  off=0;gs=[];peak=0
  for d in docs:
   h=Head(w)
   for b in d:
    t,r=h.decision();gs.append(math.log1p(r*((1/p[off] if b==t else 0)-1)));h.observe(b);off+=1
   peak=max(peak,h.s.depth)
  gain=math.fsum(gs);out[mode]={'gain_nats':gain,'bpb':-(ll+gain)/len(raw)/math.log(2),'peak_memory_entries':peak,'extra_wire_bytes':len(w)}
 return {'nbytes':len(raw),'docs':len(docs),'base_bpb':-ll/len(raw)/math.log(2),'methods':out}
