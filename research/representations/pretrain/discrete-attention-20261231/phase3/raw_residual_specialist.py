"""Conditional raw-byte residual specialists. Proper KMP-restart atom, code/table/gate co-selected.
Source syntax is proposed by positive native relation joins; zero training hits eliminate only that
read under FIXED writes. Stronger model and gate cap explicitly declared. No target annotations.
"""
from collections import defaultdict,Counter
import math,json
from raw_synthesis import segments,native_writes,external
from raw_selective_writes import _proj,_read

def _bases(docs,order):
    rows=defaultdict(Counter)
    for d in docs:
        past=[256]*order
        for x in d:
            for k in range(order+1):rows[','.join(map(str,past[-k:])) if k else ''][x]+=1
            if order:past=(past+[x])[-order:]
    return {s:{str(k):v for k,v in r.items()} for s,r in rows.items()}

def base_probs(rows,order,doc):
    old=[256]*order;out=[]
    prepared={s:(sum(c.values()),len(c),c) for s,c in rows.items()}
    for x in doc:
        n,_,c=prepared[''];p=(c.get(str(x),0)+.5)/(n+128)
        for k in range(1,order+1):
            z=prepared.get(','.join(map(str,old[-k:])))
            if z:n,j,c=z;p=(c.get(str(x),0)+j*p)/(n+j)
        out.append(p)
        if order:old=(old+[x])[-order:]
    return out

def failure(v):
    pi=[0]*len(v);j=0
    for i in range(1,len(v)):
        while j and v[i]!=v[j]:j=pi[j-1]
        if v[i]==v[j]:j+=1
        pi[i]=j
    return pi
def advance(v,pi,j,x):
    while j and x!=v[j]:j=pi[j-1]
    if x==v[j]:j+=1
    return pi[-1] if j==len(v) else j
def restart(v,pi,doc,lo,hi):
    # Longest proper prefix = suffix of previously seen raw bytes anywhere.
    # Initial state needs at most |v|-1 bytes before this new source segment.
    j=0
    for x in doc[max(0,lo-len(v)+1):lo]:j=advance(v,pi,j,x)
    for t in range(lo,hi):
        yield t,j,v[j]
        j=advance(v,pi,j,doc[t])

def _features(doc,scope):
    val=0;shift=257**scope
    for i in range(scope):val=val*257+256
    ans=[]
    for x in doc:
        ans.append(val)
        val=(val*257+x)%shift
    return ans

def region(curves,den,max_cells):
    """Default sleeps. On each selected fixed-width key pay a table cell and select
    one of at most two shared nonzero rates. Direct real objective, FP arithmetic.
    """
    best=0.;out=None
    for a in range(1,den):
        for b in range(a,den):
            vals=[]
            for v,r in curves.items():
                q,t=(r[a-1],a) if r[a-1]>=r[b-1] else (r[b-1],b)
                if q>0:vals.append((q,v,t))
            vals.sort(key=lambda z:(-z[0],z[1]))
            take=vals[:max_cells];g=math.fsum(z[0] for z in take)
            if g>best:
                best=g;out=(a,b,{str(v):j for _,v,j in take})
    return best,out

def _hits(blocks,h,bank,slots,tags,max_reads,exprids):
    atoms=[('h',i) for i in range(slots)]+[('t',i) for i in range(tags)]
    def encode(x):
        if x not in exprids:exprids[x]=len(exprids)
        return exprids[x]
    levels=[{}]
    for a in atoms:
        v=_proj(a,h)
        if v is not None:levels[0].setdefault(v,[]).append(encode(a))
    for c in range(1,max_reads+1):
        out={}
        for i in range(c):
            A=levels[i];B=levels[c-i-1]
            if len(A)*len(B)<len(bank):
                it=((r,s,bank[r,s]) for r in A for s in B if (r,s) in bank)
            else:it=((r,s,v) for (r,s),v in bank.items() if r in A and s in B)
            for r,s,v in it:
                bucket=out.setdefault(v,[])
                for x in A[r]:
                    for y in B[s]:bucket.append(encode(('g',x,y)))
        levels.append(out)
    result=defaultdict(list)
    for lev in levels:
        for v,es in lev.items():
            if isinstance(v,bytes) and v:result[v].extend(es)
    return result

def _collect(docs,bgs,features,ds,w,*,slots,native_tags,max_reads,denominator):
    D=denominator;nread=0;rows=defaultdict(lambda:defaultdict(lambda:[0.]*(D-1)))
    intern={};zneg=[math.log1p(-k/D) for k in range(1,D)]
    for doc,bg,zs in zip(docs,bgs,features):
        bank={};h=[];pit={}
        pos=[[-math.inf]+[math.log1p(k/D*(1/p-1)) for k in range(1,D)] for p in bg]
        for lo,hi,closed in segments(doc,ds):
            support=_hits(None,h,bank,slots,native_tags,max_reads,intern)
            for v,es in support.items():
                if v not in pit:pit[v]=failure(v)
                local=defaultdict(lambda:[0.]*(D-1))
                for t,j,p in restart(v,pit[v],doc,lo,hi):
                    group=zs[t]*2+int(j>0);r=local[group]
                    good=p==doc[t]
                    for m in range(1,D):r[m-1]+=pos[t][m] if good else zneg[m-1]
                for e in es:
                    d=rows[e]
                    for v1,y in local.items():
                        b=d[v1]
                        for i,x in enumerate(y):b[i]+=x
                nread+=1
            if closed:
                h=([closed]+h)[:slots];s,r,v=(_proj(a,h) for a in w)
                if s is not None and r is not None and v is not None:bank[r,s]=v
    tree=[None]*len(intern)
    for x,i in intern.items():tree[i]=x
    return rows,tree,nread

def _mask_upper(docs,bgs,ds):
    # A restarting source may match ANY byte of the section, unlike strict LCP;
    # thus only a byte never present in any earlier closed span is certified impossible.
    ub=0.
    for d,bg in zip(docs,bgs):
        seen=set()
        for l,h,c in segments(d,ds):
            ub+=math.fsum(-math.log(bg[t]) for t in range(l,h) if d[t] in seen)
            if c:seen.update(c)
    return ub

def _apply(s,doc,bg):
    if not s:return list(bg)
    ds=s['delimiters'];op=s['read'];w=s['write'];D=s['denominator'];h=[];bank={};pi={}
    z=_features(doc,s['context']);out=list(bg)
    for lo,hi,closed in segments(doc,ds):
        v=_read(op,h,bank.get)
        if isinstance(v,bytes) and v:
            if v not in pi:pi[v]=failure(v)
            for t,j,p in restart(v,pi[v],doc,lo,hi):
                k=s['cells'].get(str(z[t]*2+int(j>0)),0)
                if k:out[t]=(1-k/D)*bg[t]+k/D*int(doc[t]==p)
        if closed:
            h=([closed]+h)[:s['slots']];a,r,v=(_proj(e,h) for e in w)
            if a is not None and r is not None and v is not None:bank[r,a]=v
    return out

def logprobs(cp,doc):
    doc=bytes(doc);p=base_probs(cp['base'],cp['base_order'],doc)
    for s in cp['sources']:p=_apply(s,doc,p)
    return [math.log(x) for x in p]

def train(docs,*,base_order,slots,native_tags,max_reads,max_fronts,denominator,
          context,max_cells,max_sources,supplied_masks=None,description_charge=False):
    """Budgeted search on complete raw corpus; no oracle role labels or target masks.
    description_charge: charge an actual independently decodable UTF8 JSON source in
    nats, appropriate only if encoding this one corpus and model for a fresh receiver.
    """
    ds=[bytes(d) for d in docs]
    if not ds or not any(ds) or min(base_order,context,native_tags,max_reads,max_sources)<0 or min(denominator-1,slots,max_fronts,max_cells)<1:raise ValueError('data/resource contract')
    rows=_bases(ds,base_order);bg=[base_probs(rows,base_order,d) for d in ds];vs=[_features(d,context) for d in ds]
    cp={'format':'raw-sleeping-v1','base':rows,'base_order':base_order,'sources':[]}
    diag={'raw_bytes':sum(map(len,ds)),'base_nll':-math.fsum(math.log(p) for r in bg for p in r),
        'stages':[],'write_fronts':0,'unique_native_values_in_blocks':0,'scored_ast_count_across_fronts':0}
    if supplied_masks is None:supplied_masks=[(c,) for c in sorted(set(b''.join(ds)))]
    masks=sorted(set(map(tuple,supplied_masks)))
    for stage in range(max_sources):
        best=0.;champ=None
        rank=sorted(((_mask_upper(ds,bg,m),m) for m in masks),key=lambda a:(-a[0],a[1]))
        omitted=max([0.]+[u for u,m in rank[max_fronts:]])
        for u,m in rank[:max_fronts]:
            if u<=best:continue
            for w in native_writes(slots,native_tags):
                scores,tree,n=_collect(ds,bg,vs,m,w,slots=slots,native_tags=native_tags,max_reads=max_reads,denominator=denominator)
                diag['write_fronts']+=1;diag['unique_native_values_in_blocks']+=n;diag['scored_ast_count_across_fronts']+=len(scores)
                for eid,curves in scores.items():
                    raw,r=region(curves,denominator,max_cells)
                    if not r or raw<=best:continue
                    a,b,c=r
                    src={'delimiters':list(m),'slots':slots,'write':w,'read':external(tree,eid),
                         'context':context,'cells':c,'denominator':denominator}
                    nats=(8*math.log(2)*len(json.dumps(src,separators=(',',':')).encode()) if description_charge else 0.)
                    if raw-nats>best:best=raw-nats;champ=src
        if not champ:break
        nb=[_apply(champ,d,b) for d,b in zip(ds,bg)]
        observed=math.fsum(math.log(v/u) for b,a in zip(bg,nb) for u,v in zip(b,a))
        charge=(8*math.log(2)*len(json.dumps(champ,separators=(',',':')).encode()) if description_charge else 0.)
        if observed<=charge:break
        cp['sources'].append(champ);bg=nb
        diag['stages'].append({'true_nats_direct_float':observed,'charge':charge,'table_cells':len(champ['cells']),
                           'extra_json_bytes':len(json.dumps(champ,separators=(',',':')).encode()),'omitted_masks_upper':omitted})
    cp['diagnostics']=diag
    return cp
