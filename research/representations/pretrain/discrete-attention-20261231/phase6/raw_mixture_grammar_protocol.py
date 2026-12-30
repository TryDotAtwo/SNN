"""Preregistered causal hidden-grammar identification challenge; no generator/API passed into raw fit.
Each mode uses byte-identical random facts and queries, so even unlimited models cannot know
a conflicting first answer before a demonstration. Only the second answer may use such evidence.
No task token/line role/metadata reaches the trainer. Fact and query have equal arity 3.
"""
import random,itertools
from dataclasses import dataclass
@dataclass(frozen=True)
class Item:
    raw:bytes
    prefixes:tuple
    choices:tuple
    mode:int
def group(split,index,n):
    # Both trains and fresh eval use a shared byte alphabet, disjoint name values, no vocab-size leak.
    r=random.Random('orbit-mixed-v1/%s/%d/%d'%(split,index,n))
    atom=['%02x'%i for i in range(256) if i%2==(split!='train')]
    names=r.sample(atom,n+2);e=names[:n];rels=names[n:];P=[]
    for k in range(2):
        p=list(range(n));r.shuffle(p);P.append(p)
    inv=[[p.index(i) for i in range(n)] for p in P]
    facts=[' '.join((e[z],rels[a],e[P[a][z]]))+'\n' for z in range(n) for a in range(2)];r.shuffle(facts)
    prefix=''.join(facts);queries=[]
    for t in range(2):
        z=r.randrange(n);a,b=(r.randrange(2) for _ in range(2))
        text=' '.join((e[z],rels[a],rels[b]))+'\n'
        ys=((e[P[b][P[a][z]]]+'\n').encode(),(e[inv[b][inv[a][z]]]+'\n').encode())
        queries.append((text.encode(),ys))
    out=[]
    for mode in (0,1):
        s=prefix.encode();pre=[];cands=[]
        for text,ys in queries:
            s+=text;pre.append(s);cands.append(ys);s+=ys[mode]
        out.append(Item(s,tuple(pre),tuple(cands),mode))
    assert out[0].prefixes[0]==out[1].prefixes[0]
    return tuple(out)
def groups(split,n,byte_budget):
    acc=[];cnt=0
    while True:
        g=group(split,len(acc),n);s=sum(len(e.raw) for e in g)
        if cnt+s>byte_budget:return acc
        cnt+=s;acc.append(g)
