"""All one-category write-policy changes for a fixed causal span frontend and nested read.
Deals with non-endogenous write addresses/values, not arbitrary state feedback.
"""
from collections import defaultdict
import math
from raw_synthesis import segments,gaingrid

def category(history,anchors,slots):
    """Canonical orbit of live spans under bijections fixing explicit lexical anchors.
    Zero is missing; positive local IDs are anonymous; negative IDs are anchors.
    The index is only a feature, with no cross-document carry of fresh names.
    """
    names={};v=[]
    for i in range(slots):
        if i>=len(history):v.append(0);continue
        x=history[i]
        if x in anchors:v.append(anchors[x]);continue
        if x not in names:names[x]=1+len(names)
        v.append(names[x])
    return tuple(v)

def common_anchors(docs,ds):
    """A proposal: maximal set of fixed byte strings common to all training docs.
    Not a universal vocabulary or evidence that all common strings are constants.
    """
    s=None
    for doc in docs:
        now={c for _,_,c in segments(doc,ds) if c}
        s=now if s is None else s&now
    return sorted(s or ())

def _proj(a,h):
    if a[0]=='t':return ('tag',a[1])
    if a[0]=='h':return h[a[1]] if a[1]<len(h) else None
    raise ValueError("gated write key/value is endogenous; use generic raw replay")
def _read(expr,h,get):
    if expr[0]!='g':return _proj(expr,h)
    rel=_read(expr[1],h,get);src=_read(expr[2],h,get)
    return None if rel is None or src is None else get((rel,src))
def _vec(block,value,bg,D):
    return gaingrid(block,value,bg,D) if isinstance(value,bytes) and value else [0.]*(D-1)

def all_flips(docs,bgs,*,cfg,slots,denominator,anchors=(),suppressed=(),doc_weights=None):
    """Return base and absolute gains relative to raw bg, each at every j/D,
    for all flips with nontrivial trace overlap. All other categories give base.
    'Suppressed' flips add for existing class else delete. Runtime counts actual
    falsified independence set, not all possible programs. Data/replay are raw bytes.
    """
    if len(docs)!=len(bgs) or denominator<2 or slots<=0:raise ValueError("bad inputs")
    for d,bg in zip(docs,bgs):
        if len(d)!=len(bg) or any(not 0<p<=1 for p in bg):raise ValueError("raw causal probabilities required")
    sc=tuple(anchors); aid={x:-(j+1) for j,x in enumerate(sc)}
    if len(aid)!=len(sc):raise ValueError("duplicate anchor")
    off=set(map(tuple,suppressed));D=denominator;total=[0.]*(D-1);diff=defaultdict(lambda:[0.]*(D-1))
    diag=dict(base_queries=0,flip_queries=0,write_events=0,query_nodes=0,alternative_nodes=0,affected_query_events=0,observed_categories=set(),peak_keys=0,peak_pending_class_pairs=0)
    if doc_weights is None:doc_weights=[1.]*len(docs)
    if len(doc_weights)!=len(docs) or any(w<0 or not math.isfinite(w) for w in doc_weights):raise ValueError("invalid document weights")
    for doc,bg,weight in zip(docs,bgs,doc_weights):
        # latest, previous different accepted writer, and skipped proposals
        # after the most recent accepted write. A logical clear is safe here.
        top={};second={};pend={};pc=0;h=[]
        for lo,hi,closed in segments(doc,cfg['delimiters']):
            block=doc[lo:hi];qbg=bg[lo:hi];imp=set()
            def base_get(k):
                diag['query_nodes']+=1
                c,x=top.get(k,(None,None))
                alt=second.get(k,(None,None))[1]
                if c is not None and alt!=x:imp.add(c)
                for v,y in pend.get(k,{}).items():
                    if x!=y:imp.add(v)
                return x
            nominal=_read(cfg['read'],h,base_get);v0=_vec(block,nominal,qbg,D)
            for j,d in enumerate(v0):total[j]+=weight*d
            diag['base_queries']+=1;diag['affected_query_events']+=bool(imp)
            for c in imp:
                def get(k):
                    diag['alternative_nodes']+=1
                    cc,x=top.get(k,(None,None))
                    if c in off:return pend.get(k,{}).get(c,x)
                    return second.get(k,(None,None))[1] if cc==c else x
                alt=_read(cfg['read'],h,get);va=_vec(block,alt,qbg,D)
                for j,(a,b) in enumerate(zip(va,v0)):diff[c][j]+=weight*(a-b)
                diag['flip_queries']+=1
            if closed:
                h=([closed]+h)[:slots];c=category(h,aid,slots);diag['observed_categories'].add(c)
                for s,r,v in cfg['writes']:
                    src,rel,val=_proj(s,h),_proj(r,h),_proj(v,h)
                    if src is None or rel is None or val is None:continue
                    k=(rel,src);diag['write_events']+=1
                    if c in off:
                        a=pend.setdefault(k,{})
                        if c not in a:pc+=1
                        a[c]=val
                    else:
                        pc-=len(pend.pop(k,{}))
                        if k in top and top[k][0]!=c:second[k]=top[k]
                        top[k]=(c,val)
                diag['peak_keys']=max(diag['peak_keys'],len(top)+len(pend))
                diag['peak_pending_class_pairs']=max(diag['peak_pending_class_pairs'],pc)
    return total,{c:[a+b for a,b in zip(total,y)] for c,y in diff.items()},diag

def replay(doc,bg,*,cfg,slots,denominator,anchors=(),suppressed=(),ticket,return_bytes=False):
    """Independent ordinary dictionary causal replay for one actual activated program."""
    h=[];d={};off=set(map(tuple,suppressed));aid={x:-i-1 for i,x in enumerate(anchors)}
    E=ticket/denominator;ls=[];preds=[]
    for lo,hi,closed in segments(doc,cfg['delimiters']):
        v=_read(cfg['read'],h,d.get);blk=doc[lo:hi]
        for i,(x,p) in enumerate(zip(blk,bg[lo:hi])):
            pred=v[i] if isinstance(v,bytes) and i<len(v) and blk[:i]==v[:i] else None
            preds.append(pred);ls.append(math.log(p if pred is None else (1-E)*p+E*int(x==pred)))
        if closed:
            h=([closed]+h)[:slots];c=category(h,aid,slots)
            if c not in off:
                for a,b,y in cfg['writes']:
                    s0,r0,v0=_proj(a,h),_proj(b,h),_proj(y,h)
                    if s0 is not None and r0 is not None and v0 is not None:d[(r0,s0)]=v0
    return (ls,preds) if return_bytes else ls
