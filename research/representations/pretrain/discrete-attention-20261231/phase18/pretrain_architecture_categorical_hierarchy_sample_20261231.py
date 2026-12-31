"""Exact ancestral sampler for CHT1 without enumerating 256 raw-output probabilities.
Dynamic counts + native cumulative original source ticket table. RNG is for simulation only.
"""
from bisect import bisect_right
from itertools import accumulate
import random,time,hashlib
from pretrain_architecture_categorical_hierarchy_codec_20261231 import unpacktree
from pretrain_architecture_categorical_partition_codec_20261231 import labels
class Fenwick:
 def __init__(self):self.a=[0]*257;self.n=0
 def add(self,x):
    self.n+=1;j=x+1
    while j<=256:self.a[j]+=1;j+=j&-j
 @staticmethod
 def select(f,x,sub=None):
    j=0
    for b in (256,128,64,32,16,8,4,2,1):
        h=j+b
        if h>256:continue
        v=f.a[h]-(sub.a[h] if sub is not None else 0)
        if x>=v:j=h;x-=v
    if j>=256:raise ValueError('rank out of range')
    return j
class Sampler:
 def __init__(self,source,wire):
    t,e,nd,V=unpacktree(wire);self.t=t;self.src=source
    self.v=labels(V,256);self.path=[[i] for i in range(257)];self.sibs=[[] for i in range(257)];cs=[{i} for i in range(257)]
    lo=min([0,e]+[s for a,b,s in nd]);self.off=1<<-lo;self.ident=1<<(e-lo)
    for u,(a,b,s) in enumerate(nd,257):
        for f,h in ((a,b),(b,a)):
            for x in cs[f]:self.path[x].append(u);self.sibs[x].append((h,1<<(s-lo)))
        cs.append(cs[a]|cs[b])
    self.cdfs=[];self.gr=[]
    for row in source.e:
        ticks=[1+256*w for w in row];self.cdfs.append(list(accumulate(ticks)));d={}
        for x,c in enumerate(self.v):d.setdefault(c,[]).append(x)
        self.gr.append({c:(ids,list(accumulate(ticks[i] for i in ids))) for c,ids in d.items()})
    self.reset()
 def reset(self):self.src.reset();self.q=256;self.f={};self.globalf=Fenwick()
 def sample(self,rng):
    if not self.t or not self.globalf.n or rng.randrange(256)>=self.t:
        return bisect_right(self.cdfs[self.src.state],rng.randrange(65536))
    q=self.q;root=self.path[q][-1];b=[];total=0
    for node,w in [(q,self.ident)]+self.sibs[q]:
        f=self.f.get(node)
        if f is not None:
            total+=w*f.n;b.append((total,f,None,f.n))
    rootf=self.f.get(root);n=self.globalf.n-(rootf.n if rootf is not None else 0)
    if n:total+=self.off*n;b.append((total,self.globalf,rootf,n))
    rank=rng.randrange(total)
    for end,f,sub,n in b:
        if rank<end:break
    c=Fenwick.select(f,rng.randrange(n),sub)
    ids,cdf=self.gr[self.src.state][c];return ids[bisect_right(cdf,rng.randrange(cdf[-1]))]
 def observe(self,y):
    if self.t:
        c=self.v[y];self.globalf.add(c)
        for i in self.path[self.q]:
            f=self.f.get(i)
            if f is None:self.f[i]=f=Fenwick()
            f.add(c)
    self.src.observe(y);self.q=y
class DirectSampler(Sampler):
 def reset(self):super().reset();self.hist=[]
 def observe(self,y):self.hist.append((self.q,self.v[y]));self.src.observe(y);self.q=y
 def sample(self,rng):
    if not self.t or not self.hist or rng.randrange(256)>=self.t:return bisect_right(self.cdfs[self.src.state],rng.randrange(65536))
    q=self.q;root=self.path[q][-1];cats=[]
    for k,w in [(q,self.ident)]+self.sibs[q]:
        cats.append((w,[v for a,v in self.hist if k in self.path[a]]))
    cats.append((self.off,[v for a,v in self.hist if root not in self.path[a]]))
    T=sum(w*len(xs) for w,xs in cats);r=rng.randrange(T)
    for w,xs in cats:
        n=w*len(xs)
        if r<n:break
        r-=n
    c=sorted(xs)[rng.randrange(len(xs))];ids,cdf=self.gr[self.src.state][c]
    return ids[bisect_right(cdf,rng.randrange(cdf[-1]))]
def generate(source,wire,n,page,seed,slow=False):
    r=random.Random(seed);t=time.perf_counter();sam=(DirectSampler if slow else Sampler)(source,wire);setup=time.perf_counter()-t;t=time.perf_counter();out=bytearray();peak=0
    for j in range(n):
        if j%page==0:sam.reset()
        x=sam.sample(r);sam.observe(x);out.append(x)
        if (j+1)%page==0 or j==n-1:peak=max(peak,len(sam.f))
    elapsed=time.perf_counter()-t
    return dict(raw_samples=n,sample_digest=hashlib.sha256(out).hexdigest(),cold_prepare_seconds=setup,
                  generation_seconds=elapsed,raw_bytes_per_second=n/elapsed,peak_node_fenwick_count=peak)
