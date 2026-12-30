"""Optimal finite-grid background + one frozen causal program + free categorical residual.
This is a fixed-state, true-loss optimization, not an approximation to log probabilities.
Program and source features may depend on the entire raw prefix; the readout MUST NOT
change their future state updates, else use joint replay for the whole proposed edit.
"""
from collections import defaultdict
import math,json,heapq
import raw_residual_specialist as core
from raw_selective_writes import _proj,_read
from raw_synthesis import segments

def trace(src,doc):
    """Outputs one candidate byte or None; ignores old emit gate/weight.
    All raw structural state advances on every byte regardless of current emit choice.
    """
    hist=[];bank={};pi={};out=[None]*len(doc)
    for lo,hi,closed in segments(doc,src['delimiters']):
        val=_read(src['read'],hist,bank.get)
        if isinstance(val,bytes) and val:
            if val not in pi:pi[val]=core.failure(val)
            for t,j,v in core.restart(val,pi[val],doc,lo,hi):out[t]=v
        if closed:
            hist=([closed]+hist)[:src['slots']];a,b,c=(_proj(e,hist) for e in src['write'])
            if a is not None and b is not None and c is not None:bank[b,a]=c
    return out

def optimum(rows,D,has_q=True):
    # rows=(integer y, positive p_observed, q_observed in [0,1]). Each q comes
    # from a normalized full causal distribution, not an arbitrary reward.
    by=defaultdict(list)
    for y,p,q in rows:
        if not(0<p<=1 and 0<=q<=1):raise ValueError('invalid realized mass')
        by[y].append((p,q))
    fallback=math.fsum(math.log(p) for y,p,q in rows)
    best=fallback;ans=(D,0,{})
    for m0 in range(1,D+1):  # at least one tick of full-support p
        for mQ in range(D-m0+1) if has_q else [0]:
            offset={y:[m0*p+mQ*q for p,q in rs] for y,rs in by.items()}
            value=math.fsum(math.log(a/D) for ys in offset.values() for a in ys)
            k=D-m0-mQ;mass={}
            if k:
                pq=[(-math.fsum(math.log1p(1/a) for a in ys),y) for y,ys in offset.items()]
                heapq.heapify(pq)
                for i in range(k):
                    neg,y=heapq.heappop(pq);value-=neg;n=mass[y]=mass.get(y,0)+1
                    if i+1<k:
                        heapq.heappush(pq,(-math.fsum(math.log1p(1/(a+n)) for a in offset[y]),y))
            # math order may differ from fallback by a few ulps. Recheck chosen
            # table by the same direct likelihood definition before committing.
            if value>best:
                g=math.fsum(math.log((m0*p+mQ*q+mass.get(y,0))/D) for y,p,q in rows)
                if g>best:best=g;ans=(m0,mQ,mass)
    return best-fallback,ans

def readout(cp,doc):
    p=core.base_probs(cp['base'],cp['base_order'],doc);src=cp.get('native')
    op=trace(src,doc) if src is not None else [None]*len(doc)
    zs=core._features(doc,cp['context']);D=cp['D'];r=[]
    for t,(y,z,p0,v) in enumerate(zip(doc,zs,p,op)):
        row=cp['cells'].get(str(z))
        if row is None:r.append(p0);continue
        m0,m,lex=row; q=p0 if v is None else int(v==y)
        r.append((m0*p0+m*q+lex.get(str(y),0))/D)
    return r

def logprobs(cp,doc):
    return [math.log(p) for p in readout(cp,bytes(doc))]

def train(docs,base,order,src,*,context,D,max_cells):
    if not docs or D<2 or max_cells<0:raise ValueError('invalid capacity')
    zs=defaultdict(list)
    for doc in docs:
        d=bytes(doc);p=core.base_probs(base,order,d)
        op=trace(src,d) if src else [None]*len(d)
        labs=core._features(d,context)
        for x,p0,v,g in zip(d,p,op,labs):
            zs[g].append((x,p0,p0 if v is None else int(v==x)))
    opts=[]
    for g,ls in zs.items():
        delta,t=optimum(ls,D,bool(src))
        if delta>0:
            a,b,y=t
            opts.append((delta,g,[a,b,{str(k):v for k,v in y.items()}]))
    opts.sort(key=lambda z:(-z[0],z[1]));chosen={str(g):row for score,g,row in opts[:max_cells]}
    need_q=any(row[1] for row in chosen.values())
    conf={'format':'raw-categorical-q-v1','base':base,'base_order':order,'context':context,
          'D':D,'cells':chosen,'native':src if need_q else None}
    diag={'occupied_contexts':len(zs),'stored_cells':len(chosen),'cells_using_native':sum(row[1]!=0 for row in chosen.values()),
          'empirical_lexical_sites':sum(len(row[2]) for row in chosen.values()),'fit_gain_nats_float':math.fsum(a[0] for a in opts[:max_cells])}
    return conf,diag
