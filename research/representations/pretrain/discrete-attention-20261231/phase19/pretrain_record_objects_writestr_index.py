"""Synthesize native write guards from every string-present predicate on finite raw events.
Use suffix automaton end-position classes + per-event union of suffix-link-tree paths.
Exact weighted distinct-event score, not frequency of matches inside one event. No domain tokens.
"""
import numpy as np
class Index:
 def __init__(self,words):
  # Coalesce identical raw writer events. Unique sentinel distinct from all byte outcomes.
  words=list(dict.fromkeys(words));self.words=words;self.ids={w:i for i,w in enumerate(words)}
  nxt=[{}];link=[-1];length=[0];end=[-1];last=0;concat=[];points=[];safe=[]
  def add(c,pos):
   nonlocal last
   v=len(link);nxt.append({});length.append(length[last]+1);link.append(0);end.append(pos);p=last
   while p!=-1 and c not in nxt[p]:nxt[p][c]=v;p=link[p]
   if p!=-1:
    q=nxt[p][c]
    if length[p]+1==length[q]:link[v]=q
    else:
     h=len(link);nxt.append(nxt[q].copy());length.append(length[p]+1);link.append(link[q]);end.append(end[q])
     while p!=-1 and nxt[p].get(c)==q:nxt[p][c]=h;p=link[p]
     link[q]=link[v]=h
   last=v;return v
  for w in words:
   obs=[]
   for j,c in enumerate(w):
    concat.append(c);safe.append(j+1);obs.append(add(c,len(concat)-1))
   points.append(obs);concat.append(256);safe.append(0);add(256,len(concat)-1)
  n=len(link);children=[[] for _ in link]
  for i,p in enumerate(link[1:],1):children[p].append(i)
  tin=np.zeros(n,dtype=np.int64);tout=tin.copy();order=[];stack=[0]
  while stack:
   u=stack.pop()
   if u<0:tout[~u]=len(order);continue
   tin[u]=len(order);order.append(u);stack.append(~u);stack.extend(children[u])
  # Binary lifting: nodes of consecutive DFS point union paths subtract exactly one LCA.
  par=np.array([0]+link[1:]);up=[par]
  for _ in range(max(0,n.bit_length()-1)):up.append(up[-1][up[-1]])
  def lca(a,b):
   if tin[a]<=tin[b]<tout[a]:return a
   if tin[b]<=tin[a]<tout[b]:return b
   for jump in reversed(up):
    p=jump[a]
    if not tin[p]<=tin[b]<tout[p]:a=p
   return par[a]
  W=[];U=[];M=[];V=[]
  for h,row in enumerate(points):
   pts=sorted(set(row),key=tin.__getitem__);W.extend([h]*len(pts));U.extend(tin[pts])
   for a,b in zip(pts,pts[1:]):M.append(h);V.append(tin[lca(a,b)])
  self.W=np.asarray(W,dtype=np.int64);self.U=np.asarray(U,dtype=np.int64);self.M=np.asarray(M,dtype=np.int64);self.V=np.asarray(V,dtype=np.int64)
  self.tin=tin;self.tout=tout;self.nodes=n;self.raw_length=sum(map(len,words));self.concat=concat
  self.end=np.array(end);self.lens=np.zeros(n,dtype=np.int64)
  for i in range(1,n):
   k=length[link[i]]+1
   if k<=safe[end[i]]:self.lens[i]=k # shortest legal representative and hence least wire length in class.
  self.legal=np.flatnonzero(self.lens)
 def all(self,weight):
  if len(weight)!=len(self.words):raise ValueError('one signed score per observed event')
  d=np.bincount(self.U,weights=weight[self.W],minlength=self.nodes)-np.bincount(self.V,weights=weight[self.M],minlength=self.nodes)
  c=np.empty(self.nodes+1);c[0]=0.;np.cumsum(d,out=c[1:])
  return c[self.tout]-c[self.tin]
 def string(self,i):
  k=int(self.lens[i]);p=int(self.end[i]);return bytes(self.concat[p+1-k:p+1]) if k else None
def verify():
 # Different writer weights, repeated matches, overlapping patterns, empty records, all byte values legal.
 import random,itertools
 rng=random.Random(867);n=0
 for _ in range(40):
  S=list(dict.fromkeys(bytes(rng.randrange(4) for j in range(rng.randrange(9))) for i in range(9)));idx=Index(S);g=np.array([rng.randrange(-8,9) for w in S]);V=idx.all(g)
  expect={}
  for w in S:
   for i in range(len(w)):
    for j in range(i+1,len(w)+1):
     s=w[i:j];sv=tuple(k for k,x in enumerate(S) if s in x);v=sum(int(g[k]) for k in sv);expect[s]=(sv,v)
  for k in idx.legal:
   s=idx.string(k);assert V[k]==expect[s][1];n+=1
  short={}
  for s,(sv,v) in expect.items():short[sv]=min(short.get(sv,len(s)),len(s))
  obs={}
  for i in idx.legal:
   s=idx.string(i);sv=expect[s][0];obs[sv]=min(obs.get(sv,len(s)),len(s))
  assert short==obs
 return n
