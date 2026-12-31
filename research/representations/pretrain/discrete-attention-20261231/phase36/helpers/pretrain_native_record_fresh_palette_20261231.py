"""Direct finite-palette control for RF1. Context-dependent incumbent Q
restricted to explicit learned finite raw vocabulary (minus same causal
exclusions), exact fallback at exhaustion. No source weights. Uses all
admitted same-site arms and all raw events, not just favorable hits.
"""
from collections import Counter,defaultdict
from time import perf_counter
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_fresh_deploy_20261231 as R
import pretrain_native_record_fresh_fit_20261231 as T
import pretrain_native_record_fresh_verify_20261231 as V

def plan(A,M):
    D={};stats=Counter()
    for key,E in M.items():
        names=tuple(sorted({x.word for x in E if x.closed}))
        if not names:continue
        q=R.palette(names)
        for s in (0,1,2):
            if E[0].scope[s] is None:continue
            z=A.one;work=0;available=0
            for x in E:
                S=set(x.scope[s]);U=tuple(w for w in names if w not in S)
                work+=len(U);available+=bool(U)
                if U and (not x.closed or x.word in U):z=A.mul(z,A.div(A.one,x.mass))
            price=len(R.row_wire(key,s,1,q))
            if not available or X.cmp(A.shift(z,-8*price)[1],A.one[0])<=0:
                stats['safe_code_pruned']+=1;continue
            D[key,s]=(names,q);stats['admitted']+=1;stats['name_set_terms']+=work;stats['candidate_events']+=len(E)
    return D,dict(stats)

def fit(A,D,g,h,M,W,P):
    C=defaultdict(list);seen=Counter();t=perf_counter()
    Q=defaultdict(dict)
    for (key,s),(names,w) in P.items():Q[key][s]=(names,w)
    for d in D:
        B=R.FieldBase(g,h,A,W)
        for a,b,y,cl,delim in V.fields(d,g.S):
            key=B.key;x=M[key][seen[key]];seen[key]+=1;assert (x.word,x.closed)==(y,cl)
            cache={}
            for s,(names,q) in Q.get(key,{}).items():
                S=set(x.scope[s]);U=tuple(w for w in names if w not in S)
                if not U:r=A.one
                elif cl and y not in U:r=A.zero
                else:
                    if U not in cache:cache[U]=B.set_mass(U)
                    Z=cache[U]
                    if not Z[0][0]:raise ArithmeticError('positive finite palette normalizer')
                    r=A.div(A.one,Z) if cl else A.div(A.div(B.set_mass(tuple(v for v in U if v.startswith(y))),Z),x.mass)
                C[key,s].append(r)
            if cl:B.finish(y,delim)
    assert all(seen[k]==len(e) for k,e in M.items())
    out=defaultdict(list);counts=Counter()
    for (key,s),(names,q) in P.items():
        g,z,ok,n=T.gatefit(A,C[key,s]);price=len(R.row_wire(key,s,1,q));net=A.shift(z,-8*price) if g else A.one
        out[key].append(dict(key=key,scope=s,gate=g,source=q,name='dynamic_palette',wire_bytes=price if g else 0,raw=z,net=net,
                             gate_certified=ok,product_checks=n,meta=dict(palette_names=len(names))))
        counts['gate_fits']+=1;counts['uncertified_gates']+=not ok;counts['product_checks']+=n
    return dict(out),dict(counts,seconds=perf_counter()-t,wb_set_cache_records=len(W.setcache),wb_word_cache_records=len(W.wordcache),wb_probability_records=len(W.cache))

def restore(A,E,seed,h):
    """Reuse previously complete exact selected arm witnesses, not repeat
    old candidate search. Rebuild exact actual row objective from frozen
    RF1 bytes and same event tape. Compare old aggregate interval."""
    arms={}
    for name,v in seed.items():
        wire=bytes.fromhex(v['wire_hex']);head,D=R.unpack(wire);assert head==h
        meta={tuple(x['key']):x for x in v['selected']};M={k:T.off(A,k) for k in E}
        for k,(s,g,q) in D.items():
            x=T.candidate(A,k,E[k],s,q,meta[k]['name'])
            assert x['gate']==g
            if 'edit' in meta[k]:x['edit']=meta[k]['edit']
            M[k]=x
        w,r,_,_=T.finalize(A,h,M);assert w==wire
        old=v['raw'];assert X.cmp(r[0],old[1])<=0 and X.cmp(old[0],r[1])<=0
        arms[name]=M
    return arms
def combine(A,arms,palette):
    M={};stats=Counter()
    # Old base-conditioned arm remains source-free. New direct control is
    # any old direct row or same finite support with inherited Q weights.
    for name,T0 in arms.items():
        N={}
        for k,x in T0.items():
            Q=palette.get(k,()) if name in ('direct_combined','fresh_all') else tuple(v for v in palette.get(k,()) if not v['scope']) if name=='lex_unconditioned' else ()
            y,u=T.best(A,k,[x,*Q]);N[k]=y;stats[name+'_new_unresolved']+=u
            if y is not x and y['gate']:stats[name+'_new_palette_rows']+=1
        M[name]=N
    return M,dict(stats)
