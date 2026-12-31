from fractions import Fraction as F
from collections import Counter
from random import Random
from pathlib import Path
import hashlib,struct
from bank_partition import *
from bank_partition_prefix import Prefix
def partitions(K):
    def rec(i,G):
        if i==K:yield canonical(G,K);return
        for j in range(len(G)):
            G[j].append(i);yield from rec(i+1,G);G[j].pop()
        G.append([i]);yield from rec(i+1,G);G.pop()
    return rec(0,[])
def test():
    R=Random(20261231);counts=Counter();E=((0,None,False),(2,-2,False),(0,None,True));prior=(4,2,3);D=9;cp=b'APQ1dummy'
    for _ in range(48):
        K=R.randint(2,6);cls=tuple(R.randrange(K)for q in range(K));events=[]
        for d in range(2):
            C=Counter()
            for t in range(R.randint(5,15)):
                q=R.randrange(K);y=R.randrange(3);b=F(R.randint(1,3),4)
                events.append((d,q,y,b,t,C[y],(F(R.randint(1,4),5),)));C[y]+=1
        B=Bank(events,E,prior,D,K);G=list(partitions(K));W={}
        for g in G:
            z=B.likelihood(g);assert z==B.replay(g);counts['full_replays']+=1
            p=encode(cp,g,cls);z0,h=decode(p,cls);assert z0==cp and h==g
            counts['codec_roundtrip']+=1;W[g]=z/2**(8*(len(p)-len(cp)))
        front=hard_memory_frontier(B,cls,cp)
        sp={tuple((q,)for q in range(K)),groups_of(cls),(tuple(range(K)),)}
        for mem,v,g,n in front:
            assert v==max(v0 for g0,v0 in W.items()if memory(g0,K,len(E),map_mode='none' if g0 in sp else 'dense')<=mem)
            counts['memory_frontier_points']+=1
        for m in range(1,K+1):
            z=optimum(B,cls,cp,m);assert z[0]==max(v for g,v in W.items()if len(g)<=m);counts['cap_optima']+=1
        for j in range(10):
            a,b=R.choice(G),R.choice(G);assert B.delta(a,b)==B.likelihood(b)/B.likelihood(a);counts['arbitrary_edits']+=1
        allowed={S for g in G for S in g if R.randrange(4)!=0};allowed.update((q,)for q in range(K))
        z=optimum(B,cls,cp,allowed=allowed);assert z[0]==max(v for g,v in W.items()if all(S in allowed for S in g));counts['restricted_optima']+=1
        sets=sorted({S for g in G for S in g});p,L=Prefix(B).eval(sets);assert p==tuple(B.score(S)for S in sets)
        counts['prefix_candidates']+=len(sets);counts['prefix_dense_steps']+=L['input_sequence_cells'];counts['prefix_shared_steps']+=L['distinct_prefix_steps']
    K=3;events=[]
    for d in range(6):
        for q in range(K):events.append((d,q,0,F(1,256),q,q,()))
    B=Bank(events,((0,None,False),(0,None,False)),(4,4),8,K);cls=(0,1,2);I=tuple((q,)for q in range(K));base=B.likelihood(I);trap=[]
    for g in partitions(K):
        p=encode(cp,g,cls);obj=B.likelihood(g)/base/2**(8*(len(p)-len(cp)))
        if len(g)==2:assert obj<1;trap.append(float(obj))
        if len(g)==1:assert obj>1;winner=float(obj)
    return dict(counts=counts,trap=dict(pair_priced_ratios=trap,whole_priced_ratio=winner),status='PASS')
def deploy_test(root,selected=None):
    from bank_partition_deploy import Decoder,base_model
    cp=(root/'warpeace_scale_program_mix_q8_prior_full.bin').read_bytes();A,info,cls,E,prior,D=base_model(cp);K=len(cls)
    raw=b'Entry 17: aabb aabb; bbaa.';I=tuple((q,)for q in range(K));G=groups_of(cls);All=(tuple(range(K)),)
    q=K-1;seen=[]
    for t,y in enumerate(raw):
        if q not in seen:seen.append(q)
        q=int(A['go'][A['root']if not t else q,y])
    pair=tuple(sorted(seen[:2]));H=canonical([pair]+[(q,)for q in range(K)if q not in pair],K)
    events=[];M=Decoder(cp);orig=F(1)
    for y in raw:events.append(M.events(y));orig*=M.observe(y)
    B=Bank(events,tuple((a,b if g==1 else None,g==2)for a,g,b in E),prior,D,K);assert orig==B.likelihood(I)
    records=[]
    for g in (I,G,All,H)+(()if selected is None else(selected,)):
        w=encode(cp,g,cls);m=Decoder(w);z=F(1)
        for y in raw:
            v=m.exact();assert sum(v)==1;p=m.observe(y);assert p==v[y];z*=p
        assert z==B.likelihood(g)==B.replay(g)
        records.append(dict(banks=len(g),wire=len(w),runtime_banks=m.bank_count,mapping_width=m.mapping_width,sha=hashlib.sha256(w).hexdigest()))
    return dict(cp_sha=hashlib.sha256(cp).hexdigest(),events=len(raw),records=records,status='PASS')
