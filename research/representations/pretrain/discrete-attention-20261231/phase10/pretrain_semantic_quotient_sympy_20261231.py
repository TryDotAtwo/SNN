"""Exact semantic observer quotient for weighted acyclic concat/copy
execution forests. Child slots are independent draws; repeated Ref(slot)
copies the SAME semantic draw. Shared global dependencies must be made
explicit in the node state or a joint slot distribution.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import math

@dataclass(frozen=True)
class Prod:
    weight:F
    children:tuple # independent slots; same node ID may appear multiple times
    template:tuple # bytes constants or integer child slot references
    ops:int=0

class WordObserver:
    """DFA of exact target word or prefix cylinder; transition monoid."""
    def __init__(self,y,prefix=False):
        self.y=bytes(y);self.m=len(y);self.dead=self.m+1;self.prefix=bool(prefix)
        self.identity=tuple(range(self.m+2));self.cache={}
    def literal(self,w):
        if w in self.cache:return self.cache[w]
        m=self.m;d=self.dead;y=self.y;k=len(w);out=[]
        for i in range(m+1):
            if self.prefix:
                n=min(k,m-i)
                out.append(min(i+k,m) if y[i:i+n]==w[:n] else d)
            else:
                out.append(i+k if i+k<=m and y.startswith(w,i) else d)
        out.append(d);z=tuple(out);self.cache[w]=z;return z
    def concat(self,a,b):
        return tuple(b[i] for i in a)
    def accepted(self,a):return a[0]==self.m
    def cardinality_upper(self):
        # #nonempty substrings <= m(m+1)/2, identity/empty + dead.
        # Prefix additionally <=m distinct longest-compatible suffix masks.
        return self.m*(self.m+1)//2+2+(self.m if self.prefix else 0)

class LiteralObserver:
    identity=b''
    def literal(self,w):return w
    def concat(self,a,b):return a+b

def compose_template(observer,template,values):
    y=observer.identity
    for item in template:
        w=values[item] if isinstance(item,int) else observer.literal(item)
        y=observer.concat(y,w)
    return y

def structural(productions,maxops=2):
    """Node i may use only children j<i. Positive weighted derivation mass
    by saturated operation count, irrespective of semantic output.
    """
    z=[]
    for i,es in enumerate(productions):
        cur=[F(0)]*(maxops+1)
        for e in es:
            assert e.weight>=0 and e.ops>=0 and all(0<=j<i for j in e.children)
            assert all(isinstance(x,bytes) or (isinstance(x,int) and 0<=x<len(e.children)) for x in e.template)
            if not e.weight:continue
            # Convolve finite statistic, rather than Cartesian counts.
            a=[F(0)]*(maxops+1);a[min(maxops,e.ops)]=e.weight
            for j in e.children:
                b=[F(0)]*(maxops+1)
                for k,v in enumerate(a):
                    if not v:continue
                    for l,u in enumerate(z[j]):
                        if u:b[min(maxops,k+l)]+=v*u
                a=b
            for k,v in enumerate(a):cur[k]+=v
        z.append(tuple(cur))
    return z

def inside(productions,observer,maxops=2,entry_cap=None,work_cap=None):
    """Exact by default; bounded tables retain subset derivations. Caps count
    per-node entries / evaluated tuple products, NOT physical bytes/time.
    Structural convolution always runs and charged separately.
    """
    assert entry_cap is None or entry_cap>=0
    assert work_cap is None or work_cap>=0
    Z=structural(productions,maxops);tables=[];work=0;drops=0;peak=0
    for i,es in enumerate(productions):
        cur=defaultdict(F)
        for e in es:
            if not e.weight:continue
            pools=[tuple(tables[j].items()) for j in e.children]
            for combo in product(*pools):
                if work_cap is not None and work>=work_cap:break
                work+=1;k=min(maxops,e.ops+sum(key[0] for key,w in combo));v=e.weight
                values=[]
                for (count,x),w in combo:v*=w;values.append(x)
                if not v:continue
                a=compose_template(observer,e.template,values);cur[k,a]+=v
                if entry_cap is not None and len(cur)>entry_cap:
                    key=min(cur,key=lambda x:(cur[x],repr(x)))
                    cur.pop(key);drops+=1
            if work_cap is not None and work>=work_cap:break
        sums=[F(0)]*(maxops+1)
        for (k,y),w in cur.items():sums[k]+=w
        assert all(a<=b for a,b in zip(sums,Z[i]))
        if isinstance(observer,WordObserver):
            assert len(cur)<=(maxops+1)*observer.cardinality_upper()
        tables.append(dict(cur));peak=max(peak,len(cur))
    return tables,Z,{'tuple_products':work,'dropped_entries':drops,'max_entries_per_node':peak,
                     'total_entries':sum(map(len,tables))}
def observe(productions,y,prefix=False,maxops=2,wanted=None,entry_cap=None,work_cap=None):
    o=WordObserver(y,prefix);a,z,m=inside(productions,o,maxops,entry_cap,work_cap)
    wanted=maxops if wanted is None else wanted
    total=z[-1][wanted];ret=sum(v for (k,q),v in a[-1].items() if k==wanted)
    lo=sum(v for (k,q),v in a[-1].items() if k==wanted and o.accepted(q))
    return (lo,lo+total-ret),total,sum(z[-1]),m

def uv(w,i):
    n=0;s=0
    while True:
        x=w[i];i+=1;n|=(x&127)<<s
        if x<128:return n,i
        s+=7
def field(w,i):
    n,i=uv(w,i);return w[i:i+n],i+n
def decode_rt1(w):
    assert w[:4]==b'RT1\n';n,i=uv(w,4);r=[]
    for _ in range(n):
        kind,g=w[i:i+2];i+=2;assert kind in (0,1) and g in (1,2,3)
        p,i=field(w,i);s,i=field(w,i)
        if kind:
            z,i=uv(w,i);parts=[]
            for _ in range(z):u,i=field(w,i);parts.append(u)
            assert len(parts)>=2;r.append((g,p,s,tuple(parts)))
        else:r.append((g,p,s,None))
    assert i==len(w);return tuple(r)
def trie_add(T,a,j):
    t=T
    for b in a:t=t.setdefault(b,{})
    t.setdefault(None,[]).append(j)
def trie_get(T,a):
    t=T;out=list(t.get(None,()))
    for b in a:
        t=t.get(b)
        if t is None:break
        out.extend(t.get(None,()))
    return out

class RuleBank:
    """Frozen RT1 order/gates. Recursive grammar only strict nonempty
    subcapture rules. At each input, sequential Bernoulli choices among
    matching strict rules (no learned prior invented); skip all = identity.
    Output content excludes outer LF until root framing.
    """
    def __init__(self,rows):
        self.rows=tuple(rows);self.F={};self.R={};self.cache={};self.countcache={}
        self.direct_by_literal={}
        for i,(g,p,s,parts) in enumerate(rows):
            if parts is None:self.direct_by_literal.setdefault(p,[]).append(i);continue
            if len(p)>=len(s):trie_add(self.F,p,i)
            else:trie_add(self.R,s[::-1],i)
    def matches(self,x):
        for i in sorted(set(trie_get(self.F,x)+trie_get(self.R,x[::-1]))):
            g,p,s,parts=self.rows[i]
            if len(x)<=len(p)+len(s) or not x.startswith(p) or not x.endswith(s):continue
            z=x[len(p):len(x)-len(s) if s else len(x)]
            yield i,g,z,parts
    def direct(self,x):
        # Actual original frozen first-match across literal/open sources.
        options=list(self.direct_by_literal.get(x,()))
        options.extend(i for i,g,z,parts in self.matches(x))
        if not options:return None,F(0)
        i=min(options);g,p,s,parts=self.rows[i]
        if parts is None:return s+b'\n',F(g,4)
        z=x[len(p):len(x)-len(s) if s else len(x)]
        return z.join(parts)+b'\n',F(g,4)
    def choices(self,x):
        if x not in self.cache:
            rem=F(1);r=[]
            for i,g,z,parts in self.matches(x):
                if len(z)>=len(x):continue # well-foundedness; direct preserved
                w=rem*F(g,4);rem*=1-F(g,4)
                if w:r.append((w,z,parts))
            self.cache[x]=(rem,tuple(r))
        return self.cache[x]
    def counts(self,x):
        # Iterative DAG evaluation, no arbitrary recursion depth.
        stack=[(x,False)]
        while stack:
            u,done=stack.pop()
            if u in self.countcache:continue
            rem,cs=self.choices(u)
            if not done:
                stack.append((u,True))
                for _,v,_ in cs:
                    if v not in self.countcache:stack.append((v,False))
            else:
                z=[rem,F(0),F(0)]
                for w,v,p in cs:
                    a,b,c=self.countcache[v];z[1]+=w*a;z[2]+=w*(b+c)
                assert sum(z)==1;self.countcache[u]=tuple(z)
        return self.countcache[x]
    def forest(self,x):
        seen=set();stack=[x]
        while stack:
            u=stack.pop()
            if u in seen:continue
            seen.add(u);stack.extend(v for _,v,_ in self.choices(u)[1])
        order=sorted(seen,key=lambda v:(len(v),v));idx={v:i for i,v in enumerate(order)};G=[]
        for u in order:
            rem,choices=self.choices(u);es=[]
            if rem:es.append(Prod(rem,(),(u,),0))
            for w,z,parts in choices:
                t=[]
                for j,p in enumerate(parts):
                    if j:t.append(0)
                    t.append(p)
                es.append(Prod(w,(idx[z],),tuple(t),1))
            G.append(tuple(es))
        G.append((Prod(F(1),(idx[x],),(0,b'\n'),0),));return G
    def mass(self,x,y,complete,entry_cap=None,work_cap=None):
        alpha=self.counts(x)[2]
        if not alpha:return (F(0),F(0)),alpha,{'tuple_products':0,'total_entries':0}
        z,a,total,m=observe(self.forest(x),y,prefix=not complete,entry_cap=entry_cap,work_cap=work_cap)
        assert total==1 and a==alpha
        return z,alpha,m

def controls():
    import random
    rng=random.Random(0);checks=0;capchecks=0
    # General independent slots, repeated draw within template, same child
    # node in independent slots, empty constants and deleting slots.
    for seed in range(32):
        G=[(Prod(F(1,3),(),(b'a',),0),Prod(F(2,3),(),(b'b',),0))]
        for j in range(1,4):
            es=[]
            for _ in range(2):
                slots=tuple(rng.randrange(j) for k in range(rng.randrange(3)))
                t=[]
                for n in range(rng.randint(1,4)):
                    t.append(rng.randrange(len(slots)) if slots and rng.randrange(2) else bytes([97+rng.randrange(3)]))
                es.append(Prod(F(1,2),slots,tuple(t),rng.randrange(2)))
            G.append(tuple(es))
        actual,z,_=inside(G,LiteralObserver());ans=actual[-1]
        targets={b'',b'a',b'aa',b'ab',b'abc',b'zzz'}
        targets.update(x for (k,x) in ans if len(x)<=20)
        for y in targets:
            for prefix in (False,True):
                for wanted in (0,1,2):
                    truth=sum(w for (k,x),w in ans.items() if k==wanted and (x.startswith(y) if prefix else x==y))
                    v,t,Z,_=observe(G,y,prefix,wanted=wanted)
                    assert v==(truth,truth) and t==z[-1][wanted] and Z==sum(z[-1]);checks+=1
                    for cap,budget in ((1,None),(None,3)):
                        v,*_=observe(G,y,prefix,wanted=wanted,entry_cap=cap,work_cap=budget)
                        assert v[0]<=truth<=v[1];capchecks+=1
    # Dedicated copy-shared witness: output aa or bb, never ab/ba.
    G=[(Prod(F(1,2),(),(b'a',)),Prod(F(1,2),(),(b'b',))),
       (Prod(F(1),(0,),(0,0),1),)]
    assert observe(G,b'ab',wanted=1)[0]==(F(0),F(0))
    assert observe(G,b'aa',wanted=1)[0]==(F(1,2),F(1,2))
    # Monoid class bound on all short binary strings (exact/prefix).
    monoid=0
    for y in [b'',b'a',b'ab',b'aba',b'aaaa',b'abba',b'ababa']:
        for p in (False,True):
            o=WordObserver(y,p);S=set()
            for n in range(0,len(y)+3):
                for u in product(b'ab',repeat=n):S.add(o.literal(bytes(u)))
            assert len(S)<=o.cardinality_upper();monoid+=len(S)
    return {'generic_exact_checks':checks,'bounded_checks':capchecks,'monoid_classes_checked':monoid}

def lcp(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return a[:n]
def lcs(a,b):return lcp(a[::-1],b[::-1])[::-1]
def cut_suffix(x,s):return x[:-len(s)] if s else x
def uvwire(n):
    y=bytearray()
    while n>=128:y.append((n&127)|128);n>>=7
    y.append(n);return bytes(y)
def fw(x):return uvwire(len(x))+x

@dataclass(frozen=True)
class Frame:
    src_pre:bytes
    src_suf:bytes
    out_pre:bytes
    out_suf:bytes
    def inner(self,x):
        if len(x)<=len(self.src_pre)+len(self.src_suf):return None
        if not x.startswith(self.src_pre) or not x.endswith(self.src_suf):return None
        return cut_suffix(x[len(self.src_pre):],self.src_suf)
    def compatible(self,row):
        g,p,s,parts=row
        return parts is not None and p.startswith(self.src_pre) and s.endswith(self.src_suf) and parts[0].startswith(self.out_pre) and parts[-1].endswith(self.out_suf)
    def strip(self,row):
        assert self.compatible(row)
        g,p,s,parts=row;pp=p[len(self.src_pre):];ss=cut_suffix(s,self.src_suf)
        oo=(parts[0][len(self.out_pre):],)+parts[1:-1]+(cut_suffix(parts[-1],self.out_suf),)
        assert p==self.src_pre+pp and s==ss+self.src_suf and parts==(self.out_pre+oo[0],)+oo[1:-1]+(oo[-1]+self.out_suf,)
        return g,pp,ss,oo
    @classmethod
    def meet(cls,a,b):
        _,p,s,x=a;_,q,t,y=b;assert x is not None and y is not None
        return cls(lcp(p,q),lcs(s,t),lcp(x[0],y[0]),lcs(x[-1],y[-1]))

def frames(rows):
    # Scoped structural candidate family: pairwise maximal componentwise
    # shared boundaries, no hand-written prompt/indent tokens. Any useful
    # smaller nonmaximal frame not implied; do not claim exhaustive all splits.
    cand={}
    for i,a in enumerate(rows):
        if a[3] is None:continue
        for j,b in enumerate(rows[:i]):
            if b[3] is None:continue
            f=Frame.meet(a,b)
            if not (f.src_pre or f.src_suf):continue
            ref=uvwire(j)+uvwire(i)
            if f not in cand or (len(ref),ref)<(len(cand[f]),cand[f]):cand[f]=ref
    result=[]
    for f,ref in cand.items():
        r=[f.strip(x) for x in rows if f.compatible(x)]
        literal=b''.join(fw(x) for x in (f.src_pre,f.src_suf,f.out_pre,f.out_suf))
        encoding=min(b'\0'+literal,b'\1'+ref,key=lambda z:(len(z),z))
        result.append((f,tuple(r),encoding))
    return sorted(result,key=lambda z:(len(z[2]),z[2]))

class FramedBank:
    def __init__(self,frame,innerrows,encoding=b''):
        self.frame=frame;self.innerbank=RuleBank(innerrows);self.encoding=encoding
    def wire(self,g):
        # Additional module conditional on same frozen RT1 rule bank.
        assert g in (1,2,3)
        return b'RF1'+bytes([g])+self.encoding
    def counts(self,x):
        u=self.frame.inner(x)
        return (F(1),F(0),F(0)) if u is None else self.innerbank.counts(u)
    def mass(self,x,y,complete,entry_cap=None,work_cap=None):
        u=self.frame.inner(x)
        a=F(0) if u is None else self.innerbank.counts(u)[2]
        if not a:return (F(0),F(0)),a,{'total_entries':0,'tuple_products':0}
        G=self.innerbank.forest(u);e=G[-1][0]
        G[-1]=(Prod(e.weight,e.children,(self.frame.out_pre,0,self.frame.out_suf,b'\n'),0),)
        z,aa,Z,m=observe(G,y,not complete,entry_cap=entry_cap,work_cap=work_cap)
        assert aa==a and Z==1
        return z,a,m

def decode_frame(w,rows):
    assert w[:3]==b'RF1';g=w[3];mode=w[4];i=5
    if mode==0:
        a,i=field(w,i);b,i=field(w,i);c,i=field(w,i);d,i=field(w,i);f=Frame(a,b,c,d)
    else:
        assert mode==1;j,i=uv(w,i);k,i=uv(w,i);f=Frame.meet(rows[j],rows[k])
    assert i==len(w)
    r=[f.strip(x) for x in rows if f.compatible(x)]
    return g,FramedBank(f,r,w[4:])
