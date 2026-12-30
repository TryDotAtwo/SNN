"""Protocol / integration test for an intervention-identifiable raw language-model target.
No neural trainer or paid calls. Only selftest reads TRAIN namespace. No held-out data opened
by this script's default, and public CLUTRR is entirely separate. Python stdlib.
"""
import hashlib,itertools,json,math,random
from collections import Counter
from dataclasses import dataclass

def sid(x):return hashlib.sha256(x.encode()).digest()
def ids(split,width=2):
    tag={'train':0,'development':1,'final':2}[split]
    # All three splits share the same 16 raw bytes, NEVER an entity/relation identifier.
    alphabet='0123456789abcdef'
    return [''.join(x) for x in itertools.product(alphabet,repeat=width)
            if int.from_bytes(sid('pretrain-object-split-v1:'+''.join(x))[:8],'big')%3==tag]
@dataclass(frozen=True)
class Example:
    p:bytes
    y:bytes
    aa:tuple
    u:int
    v:int
    @property
    def raw(self):return self.p+self.y

def group(split,index,n=2,width=2):
    if n<2 or index<0:raise ValueError('two interchangeable endpoints necessary')
    pool=ids(split,width); rng=random.Random(int.from_bytes(sid(f'raw-v1:{split}:{index}:{n}:{width}'),'big'))
    if 3*n+2>len(pool):raise ValueError('raise declared identifier width')
    names=rng.sample(pool,3*n+2); a,b,c=[names[n*j:n*(j+1)] for j in range(3)]
    r,s=names[-2:]; positions=list(range(2*n));rng.shuffle(positions)
    out=[]
    for u,v in itertools.product(range(2),repeat=2):
        def t(i,flag):return (1-i if flag and i in (0,1) else i)
        # Two independently intervenable bijections. Counterbalancing is GUARANTEED,
        # not a property selected by mining successful labels, a model or validation.
        edges=[(a[i],r,b[t(i,u)]) for i in range(n)]+[(b[i],s,c[t(i,v)]) for i in range(n)]
        text=''.join(' '.join(edges[j])+'\n' for j in positions)+f'{a[0]} {r} {s} ?\n'
        candidates=tuple((x+'\n').encode() for x in c[:2]); yy=candidates[u^v]
        out.append(Example(text.encode(),yy,candidates,u,v))
    return out

def oracle(prompt):
    # Direct mathematical interpretation, kept separate as an UPPER CONTROL only.
    *facts,query=prompt.decode().strip().split('\n'); a,r,s,q=query.split()
    assert q=='?'; memory={}
    for line in facts:
        k,rel,val=line.split();memory[(k,rel)]=val
    return (memory[memory[a,r],s]+'\n').encode()

def log1pexp(a):return max(0.,a)+math.log1p(math.exp(-abs(a)))
def evaluate(groups,cond,full=None):
    """cond(prompt, candidate): scalar log prob of the candidate raw string ending LF.
    full(doc): scalar log prob of all raw bytes; free-running/sampled metrics separate.
    cond must receive NO factor IDs, annotations, private label choices, or true future.
    """
    n=ngood=ncorrect=bytesum=ansbytes=0;logitloss=margin=total_ll=ans_ll=0.
    for quartet in groups:
        correct=[]
        for e in quartet:
            l,r=[cond(e.p,z) for z in e.aa]
            d=l-r;sign=1 if e.y==e.aa[0] else -1
            if not math.isfinite(d):raise ValueError('infinite/undefined odds; report instead of pruning examples')
            correct.append((e.aa[0] if l>r else e.aa[1] if r>l else min(e.aa))==e.y)
            logitloss+=log1pexp(-sign*d);margin+=sign*d;ans_ll+=(l if sign==1 else r)
            if full is not None: total_ll+=full(e.raw)
            ansbytes+=len(e.y);bytesum+=len(e.raw);n+=1
        ncorrect+=sum(correct);ngood+=int(all(correct))
    if not n:raise ValueError('empty evaluation')
    return dict(documents=n,complete_quartets=n//4,correct=ncorrect,all_four_correct=ngood,
                conditional_two_answer_bits=logitloss/n/math.log(2),signed_interaction=margin/n,
                raw_answer_bpb=-ans_ll/ansbytes/math.log(2),raw_full_bpb=-total_ll/bytesum/math.log(2) if full else None)

def selftest():
    # No final/development examples opened here. Neither training labels nor this
    # oracle should ever be fed to an alleged raw pretraining procedure.
    results=[]
    for n in (2,3):
        gs=[group('train',j,n) for j in range(8)]
        flat=[e for q in gs for e in q]
        for q in gs:
            assert len({e.p for e in q})==4 and len({tuple(sorted(Counter(e.p).items())) for e in q})==1
            assert len({e.p.split(b'\n')[-2] for e in q})==1
            assert all(oracle(e.p)==e.y for e in q)
            assert all({e.y for e in q if getattr(e,name)==i}==set(q[0].aa) for name in ('u','v') for i in (0,1))
        # Algebraic assertions independent of a hand-selected effect size:
        # rational representative logits over full supports, test every such additive rule.
        maxcorrect=0;minbits=1000
        for f0,f1,g0,g1 in itertools.product(range(-2,3),repeat=4):
            ds=[(f0,f1)[e.u]+(g0,g1)[e.v] for e in gs[0]]
            margins=[(1 if not (e.u^e.v) else -1)*d for e,d in zip(gs[0],ds)]
            assert sum(margins)==0
            avg=sum(map(lambda z:log1pexp(-z),margins))/4/math.log(2); minbits=min(avg,minbits)
            maxcorrect=max(maxcorrect,sum(z>0 for z in margins))
        assert minbits==1 and maxcorrect==3
        results.append(dict(facts=n*2,train_quartets=len(gs),tested_additive_rules=625,
           distinct_prompts=len({e.p for e in flat}),max_additive_strict_correct_of_four=maxcorrect,
           minimum_additive_cohort_logloss_bits=minbits))
    print(json.dumps({'train_only_integrity_controls':results,'development_examined':False,'final_examined':False},indent=2))
if __name__=='__main__':selftest()
