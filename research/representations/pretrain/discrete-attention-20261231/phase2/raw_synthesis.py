"""Learn a portable compositional memory read from unlabelled raw bytes.
Causal per document, one proposed separator mask + write at a time.
Semiring support join only enumerates nonmissing expression evaluations; missing is
the background exactly. Search caps are explicit manual resource budgets, not
benchmark-dependent constants. Floating objective for measurement; exact proof
concerns real-arithmetic likelihood, not float tie ordering.
"""
import collections as C, itertools, math
from raw_relations import RawRelations
def segments(doc,ds):
    l=0
    for t,x in enumerate(doc):
        if x in ds:
            yield l,t+1,doc[l:t]
            l=t+1
    if l<len(doc):yield l,len(doc),None

def lcp(a,b):
    n=min(len(a),len(b));i=0
    while i<n and a[i]==b[i]:i+=1
    return i

def gaingrid(block, pred, bg, D):
    h=lcp(block,pred);miss=h<len(block) and h<len(pred)
    # No copy is eligible once it has missed or exhausted its stored source.
    return [math.fsum(math.log1p((j/D)*(1/bg[i]-1)) for i in range(h))
            +(math.log1p(-j/D) if miss else 0.) for j in range(1,D)]

def masks(raw, base, D, supplied=None, doc_weights=None):
    # An admissible oracle upper bound: at any raw segment a free choice of ANY
    # earlier captured span or abstention, and (even) any mixture rate per segment.
    # It accounts for all correct raw continuation bytes; disregarding negative
    # evidence and using p=1 for successes is a simpler, safe bound.
    if supplied is None:supplied=[(b,) for b in sorted(set(b''.join(raw)))]
    result=[]
    if doc_weights is None:doc_weights=[1.]*len(raw)
    for ds in supplied:
        upper=0
        for doc,q,dw in zip(raw,base,doc_weights):
            if not dw:continue
            byfirst={}
            for lo,hi,closed in segments(doc,ds):
                b=doc[lo:hi]; group=byfirst.get(b[0],())
                h=max((lcp(b,v) for v in group),default=0)
                upper+=dw*math.fsum(-math.log(q[i]) for i in range(lo,lo+h))
                if closed:byfirst.setdefault(closed[0],set()).add(closed)
        result.append((upper,tuple(ds)))
    return sorted(result,key=lambda z:(-z[0],z[1]))

def native_writes(slots, tags=1):
    # Pair orientation redundancy: if source+relation projections are exchanged
    # for the ONLY write everywhere, swapping both operands at every G node is
    # a bijection preserving all emitted bytes and unit tree costs. Enumerate
    # unordered pair of projections, allowing equality. Include fixed native tags.
    fields=[('h',i) for i in range(slots)]; keys=fields+[('t',i) for i in range(tags)]
    return [(a,b,c) for a,b in itertools.combinations_with_replacement(keys,2) for c in fields]

def configs_for(raw,bgs,slots,native_tags,max_fronts,D,supplied_masks=None):
    all_masks=masks(raw,bgs,D,supplied_masks)
    for ub,ds in all_masks[:max_fronts]:
        for w in native_writes(slots,native_tags):
            yield ub,ds,w

def _score(raw,base,D,ds,w,slots,tags,max_reads,intern,tree,doc_weights=None):
    score={}; cnt=C.Counter()
    # One accumulator per realized global syntax; support sets are particular
    # to a raw context. Atom types: bytes vs tag tuples.
    atoms=[('h',i) for i in range(slots)]+[('t',i) for i in range(tags)]
    def code(s):
        k=intern.get(s)
        if k is None:k=len(tree);intern[s]=k;tree.append(s)
        return k
    leaves={x:code(x) for x in atoms}
    if doc_weights is None:doc_weights=[1.]*len(raw)
    for doc,bg,dw in zip(raw,base,doc_weights):
        if not dw:continue
        hist=[];bank={}
        def value(a):
            return hist[a[1]] if a[0]=='h' and a[1]<len(hist) else (a if a[0]=='t' else None)
        for lo,hi,closed in segments(doc,ds):
            block=doc[lo:hi];tabs=[{}];a0=tabs[0]
            for a in atoms:
                v=value(a)
                if v is not None:a0.setdefault(v,[]).append(leaves[a])
            for c in range(1,max_reads+1):
                out={}
                for i in range(c):
                    A=tabs[i]; B=tabs[c-1-i]
                    if len(A)*len(B)<len(bank):
                        # The actual native operand/value supports determine the join order.
                        edges=((r,s,bank[(r,s)]) for r in A for s in B if (r,s) in bank)
                    else:
                        edges=((r,s,v) for (r,s),v in bank.items() if r in A and s in B)
                    for r,s,v in edges:
                        bucket=out.setdefault(v,[])
                        for x in A[r]:
                            for y in B[s]:bucket.append(code(('g',x,y)))
                tabs.append(out)
            gain={}
            for tab in tabs:
                for v,ids in tab.items():
                    if not isinstance(v,bytes) or not v:continue
                    if v not in gain:gain[v]=gaingrid(block,v,bg[lo:hi],D)
                    inc=gain[v] if dw==1 else [dw*z for z in gain[v]]
                    for e in ids:
                        vals=score.setdefault(e,[0.]*(D-1))
                        for j,d in enumerate(inc):vals[j]+=d
                        cnt[e]+=1
            if closed:
                hist=([closed]+hist)[:slots]
                src,rel,dst=map(value,w)
                if src is not None and rel is not None and dst is not None:bank[rel,src]=dst
    return score,cnt

def external(tree,i):
    op,*a=tree[i]
    return [op,*a] if op!='g' else ['g',external(tree,a[0]),external(tree,a[1])]

def fit(raw,base,*,slots,native_tags,max_reads,max_fronts,denominator,
        supplied_masks=None,supplied_writes=None,doc_weights=None):
    # base[d][t] = proper causal background P(x_t|strict prefix). Not targets read by model.
    raw=[bytes(d) for d in raw];base=list(base)
    if len(raw)!=len(base) or any(len(d)!=len(q) or any(not(0<p<=1) for p in q) for d,q in zip(raw,base)):raise ValueError("mismatched data/background")
    doc_weights=[1.]*len(raw) if doc_weights is None else list(doc_weights)
    if len(doc_weights)!=len(raw) or any(not math.isfinite(w) or w<0 for w in doc_weights):raise ValueError('invalid normalized-or-unnormalized nonnegative document weights')
    if min(slots,denominator-1,max_fronts)<1 or min(native_tags,max_reads)<0:raise ValueError("invalid resource cap")
    best=0.; winner={'denominator':denominator,'weight':0,'off':True}; nfronts=0;hyps=0;intern={};tree=[]
    by_budget={}; sz={}
    def ops(ix):
        if ix not in sz:
            v=tree[ix];sz[ix]=0 if v[0]!='g' else 1+ops(v[1])+ops(v[2])
        return sz[ix]
    all_masks=masks(raw,base,denominator,supplied_masks,doc_weights)
    for ub,ds in all_masks[:max_fronts]:
        for w in supplied_writes if supplied_writes is not None else native_writes(slots,native_tags):
            if len(w)!=3 or any(len(a)!=2 or a[0] not in ('h','t') or type(a[1])!=int or not 0<=a[1]<(slots if a[0]=='h' else native_tags) for a in w) or w[2][0]!='h':raise ValueError('fit requires native leaf write operands and captured-span destination')
            scores,counts=_score(raw,base,denominator,ds,w,slots,native_tags,max_reads,intern,tree,doc_weights)
            hyps+=len(scores);nfronts+=1
            for s,gs in scores.items():
                k,v=max(enumerate(gs,1),key=lambda kv:kv[1])
                order=ops(s);by_budget[order]=max(by_budget.get(order,0.),v)
                # Strict improvement. Exact ties retain first representative.
                if v>best:
                    best=v;winner={'off':False,'denominator':denominator,'weight':k,
                       'op':{'delimiters':list(ds),'writes':[w],'read':external(tree,s),'mix_gate':'relation-copy'}}
    # Unsearched masks must not be represented as exact coverage. ub is a math
    # upper bound; numerical bounds are diagnostic, not a directed-rounded certificate.
    meta=dict(train_gain_nats=best,raw_bytes=sum(map(len,raw)),masks=len(all_masks),front_mask_budget=max_fronts,
              omitted_mask_gain_upper_nats=max([0.]+[x for x,s in all_masks[max_fronts:]]),
              evaluated_write_fronts=nfronts,active_expr_front_pairs=hyps,distinct_active_subexpressions=len(tree),
              training_gain_by_max_read_count=[max([0.]+[v for i,v in by_budget.items() if i<=j]) for j in range(max_reads+1)])
    return winner,meta

def logprobs(cp,doc,bg,details=False):
    x=bytes(doc);p=cp['weight']/cp['denominator'];res=[];eligible=hits=0
    if not cp['off']: k=RawRelations(cp['op']);s=k.initial()
    z=zz=256
    for j,b in enumerate(x):
        q=bg[j]
        if p:
            v=k.emission_byte(s)
            if v is not None:
                eligible+=1;hits+=int(v==b);q=(1-p)*q+p*int(v==b)
            s=k.transitions(s,b,(z,zz))[0][0]
        res.append(math.log(q));zz,z=z,b
    return (res,eligible,hits) if details else res
