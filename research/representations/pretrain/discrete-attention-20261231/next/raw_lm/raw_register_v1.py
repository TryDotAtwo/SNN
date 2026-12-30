"""Raw next-byte latent register. NumPy reference; predictions always precede read.

The grammar-free state is ONE previous retained raw BYTE, not a variable-length
associative store. Gate representations and operation probabilities train jointly.
Scores in natural logs; JSON checkpoint is portable. CPU reference, not GPU.
"""
from collections import Counter, defaultdict
import json, math
import numpy as np

A=256
BOS=256

def _docs(x):
    return [x] if isinstance(x,(bytes,bytearray)) else list(x)

def _base(docs, order):
    allrows=defaultdict(Counter)
    for doc in docs:
        for t,x in enumerate(doc):
            for k in range(min(order,t)+1):
                allrows[doc[t-k:t].hex()][x]+=1
    return {c:{str(x):n for x,n in row.items()} for c,row in allrows.items()}

def _base_stream(rows, order, doc):
    cleaned = {c:(sum(row.values()),len(row),row) for c,row in rows.items()}
    for t,x in enumerate(doc):
        n,_,r=cleaned.get('',(0,0,{}))
        p=(r.get(str(x),0)+0.5)/(n+A/2)
        for k in range(1,min(order,t)+1):
            z=cleaned.get(doc[t-k:t].hex())
            if z:
                n,d,r=z
                p=(r.get(str(x),0)+d*p)/(n+d)
        yield p

def _positions(doc):
    p=pp=BOS
    for x in doc:
        yield x,(p,pp),(x,p)
        pp,p=p,x

def _leaf(tree, v):
    i=0
    while 'f' in tree[i]:
        n=tree[i]
        i=n['one'] if v[n['f']] in n['yes'] else n['zero']
    return i

def _gates(model,doc):
    den=model['denominator']
    for x,ev,wv in _positions(doc):
        er=_leaf(model['emit'],ev); wr=_leaf(model['write'],wv)
        yield x,ev,wv,er,wr,model['emit'][er]['k']/den,model['write'][wr]['k']/den

def _run(model,doc,bg,fit=False):
    # Compact storage for summation only; equivalent to the fixed 257-state
    # machine. Future names allocate unused zero-mass indices, not features.
    letters=sorted(set(doc))
    ix={v:j for j,v in enumerate(letters)}
    null=len(letters)
    alpha=np.zeros(null+1); alpha[null]=1
    hist=[]; lps=[]; gates=list(_gates(model,doc))
    for t,(x,ev,wv,er,wr,e,w) in enumerate(gates):
        j=ix[x]; b=bg[t]
        g=np.full(null+1,(1-e)*b); g[j]+=e; g[null]=b
        p=float(alpha@g)
        if not (p>0 and math.isfinite(p)):
            if fit: raise ArithmeticError("zero/nonfinite training likelihood")
            lps.extend([-math.inf]+[math.nan]*(len(doc)-t-1))
            return lps,None
        lps.append(math.log(p))
        if fit: hist.append((alpha,p))
        alpha=alpha*(g/p)
        alpha*=1-w; alpha[j]+=w
    if not fit: return lps,None
    back=np.ones(null+1)
    stats=[]
    for t in reversed(range(len(doc))):
        x,ev,wv,er,wr,e,w=gates[t]; j=ix[x]; b=bg[t]; alpha,p=hist[t]
        g=np.full(null+1,(1-e)*b); g[j]+=e; g[null]=b
        post=alpha*(g/p); cont=(1-w)*back+w*back[j]
        # Direct sum over nonempty states avoids subtracting near-identical totals.
        rd=e*alpha[j]*cont[j]/p
        no=(1-e)*b*float(alpha[:null]@cont[:null])/p
        keep=(1-w)*float(post@back); write=w*float(back[j])*float(post.sum())
        if not all(math.isfinite(i) and i>=0 for i in (rd,no,keep,write)):
            raise ArithmeticError("invalid posterior; use better scaling/precision")
        stats.extend([('emit',er,ev,no,rd),('write',wr,wv,keep,write)])
        back=g*cont/p
    return lps,stats

def _bestrow(c, den, cap):
    # Concavity places a grid optimum at floor or ceil of the continuous MLE.
    z,o=c; n=z+o
    if n==0: return (0.0,0)
    h=den*o/n
    choices={max(0,min(cap,m)) for m in (math.floor(h),math.ceil(h))}
    def term(count, prob):
        return 0.0 if count==0 else (count*math.log(prob) if prob>0 else -math.inf)
    return max((term(z,1-m/den)+term(o,m/den),m) for m in choices)

def _split(counts,den,cap):
    keys=sorted((v for v,(z,o) in counts.items() if z+o>0),
                key=lambda v:(counts[v][1]/sum(counts[v]),v))
    # Prefix and suffix sums separately; no negative residual from cancellation.
    left=[[0.,0.]]
    for v in keys:
        z,o=counts[v]; a,b=left[-1]; left.append([a+z,b+o])
    right=[[0.,0.] for _ in range(len(keys)+1)]
    for i in reversed(range(len(keys))):
        z,o=counts[keys[i]]; a,b=right[i+1]; right[i]=[a+z,b+o]
    best=None
    for k in range(1,len(keys)):
        a,lo=_bestrow(left[k],den,cap); b,hi=_bestrow(right[k],den,cap)
        if best is None or a+b>best[0]: best=(a+b,k,lo,hi)
    if not best: return None
    val,k,lo,hi=best
    # Unseen categories deterministically use pooled larger-mass group.
    if sum(left[k])<sum(right[k]):
        return val,list(keys[:k]),lo,hi
    return val,list(keys[k:]),hi,lo

def _study(model,docs,bgs):
    acc=defaultdict(lambda:defaultdict(lambda:[0.,0.]))
    obj=0.
    for doc,bg in zip(docs,bgs):
        lps,stats=_run(model,doc,bg,True);obj+=math.fsum(lps)
        for role,row,features,n0,n1 in stats:
            for j,v in enumerate(features):
                a=acc[(role,row,j)][v];a[0]+=n0;a[1]+=n1
    return obj,acc

def _upgrade(old,acc,max_leaves):
    from copy import deepcopy
    r=deepcopy(old); steps=[]; den=r['denominator']
    for role in ('emit','write'):
        # Reserve one unit of bg mass on every nonempty state so the model
        # remains a full-support language model even on unseen symbols.
        cap=den-int(role=='emit')
        leaves=[i for i,n in enumerate(r[role]) if 'k' in n]
        for row in leaves:
            c=acc[(role,row,0)]
            cnt=(math.fsum(z for z,o in c.values()),math.fsum(o for z,o in c.values()))
            if sum(cnt)==0: continue
            base,k=_bestrow(cnt,den,cap)
            r[role][row]={'k':int(k)}
            if len(leaves)>=max_leaves: continue
            for feat in (0,1):
                alt=_split(acc[(role,row,feat)],den,cap)
                if alt and alt[0]>base and alt[2]!=alt[3]:
                    steps.append((alt[0]-base,role,row,feat,*alt[1:]))
    if steps:
        # One representational edit globally this round; all old probabilities
        # already refitted. Identical scores resolve by iteration order.
        _,role,row,feat,yes,one,zero=max(steps,key=lambda s:s[0])
        tr=r[role]; p=len(tr)
        tr[row]={'f':feat,'yes':sorted(yes),'one':p,'zero':p+1}
        tr.extend([{'k':int(one)},{'k':int(zero)}])
    return r

def train(raw_train, *, order, denominator, max_leaves, max_rounds):
    """Fit one checkpoint; all four capacities/compute bounds must be supplied.
    raw_train may be one bytes object or iterable of independent bytes documents.
    An empty docs collection / no data is rejected; no raw target role labels.
    """
    if any(type(i) is not int for i in (order,denominator,max_leaves,max_rounds)):
        raise TypeError("budget values must be integers")
    if order<0 or denominator<2 or max_leaves<1 or max_rounds<0:
        raise ValueError("invalid declared resource cap")
    docs=[bytes(d) for d in _docs(raw_train)]
    if not any(docs): raise ValueError("no training bytes")
    rows=_base(docs,order);bgs=[list(_base_stream(rows,order,d)) for d in docs]
    def make(k):
        return dict(format='raw-register-v1',order=order,denominator=denominator,
                    base=rows,emit=[{'k':int(k)}],write=[{'k':denominator//2}])
    model=make(denominator//2); winner=make(0)
    base_score=sum(math.fsum(math.log(p) for p in bg) for bg in bgs)
    top=base_score; trajectory=[]
    current=sum(math.fsum(_run(model,d,b)[0]) for d,b in zip(docs,bgs))
    if current>top: top=current;winner=model
    trajectory.append(current)
    for _ in range(max_rounds):
        prev,counts=_study(model,docs,bgs);next_model=_upgrade(model,counts,max_leaves)
        new=sum(math.fsum(_run(next_model,d,b)[0]) for d,b in zip(docs,bgs))
        # True raw likelihood verification. No tolerance hides deterioration.
        if not math.isfinite(new) or new<=current: break
        trajectory.append(new); model=next_model; current=new
        if new>top: top=new; winner=model
    # Diagnostic trace is optional metadata, not needed by the predictor.
    winner['train']={'bytes':sum(map(len,docs)),'docs':len(docs),
         'accepted_full_scores':trajectory,'selected_nats':top,'baseline_nats':base_score}
    return winner

def base_logprobs(checkpoint, raw_doc):
    return [math.log(p) for p in _base_stream(checkpoint['base'],checkpoint['order'],bytes(raw_doc))]
def logprobs(checkpoint, raw_doc):
    doc=bytes(raw_doc)
    if checkpoint.get('format')!='raw-register-v1': raise ValueError("unknown checkpoint")
    bg=list(_base_stream(checkpoint['base'],checkpoint['order'],doc))
    return _run(checkpoint,doc,bg)[0]
