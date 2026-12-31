"""Semantic wire control: equal-weight finite lexical palette requires no
stored counts. Compare the same explicit raw name set and causal scopes,
including uniform masks, inherited dynamic Q and trained weighted sources.
No new data or source refit.
"""
from collections import defaultdict,Counter
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_fresh_deploy_20261231 as R
import pretrain_native_record_fresh_fit_20261231 as T
import pretrain_native_record_fresh_palette_20261231 as P

def fit(A,E,plan):
    t=perf_counter();C=defaultdict(list);stats=Counter()
    for (key,s),(V,_) in plan.items():
        q=R.palette(V,uniform=True);V=set(V);rat=[];empty=0
        for x in E[key]:
            U=V-set(x.scope[s])
            if not U:r=A.one;empty+=1
            elif x.closed and x.word not in U:r=A.zero
            else:
                n=int(x.word in U) if x.closed else sum(y.startswith(x.word) for y in U)
                r=A.div(A.point(F(n,len(U))),x.mass) if n else A.zero
            rat.append(r)
        g,z,ok,n=T.gatefit(A,rat);c=len(R.row_wire(key,s,1,q));net=A.shift(z,-8*c) if g else A.one
        C[key].append(dict(key=key,scope=s,gate=g,source=q,name='uniform_palette',wire_bytes=c if g else 0,raw=z,net=net,
                           gate_certified=ok,product_checks=n,meta=dict(palette_names=len(V),exhausted_events=empty)))
        stats['gate_fits']+=1;stats['uncertified_gates']+=not ok;stats['product_checks']+=n
    return dict(C),dict(stats,seconds=perf_counter()-t)

def restore(A,D,g,h,E,W,seed):
    """Reconstruct only already-selected exact previous witnesses, including
    inherited-Q palette. No repeats of previous search or any new fitting."""
    t=perf_counter();plans={};arms={}
    for name,r in seed.items():
        w=bytes.fromhex(r['wire_hex']);head,rows=R.unpack(w);assert head==h
        meta={tuple(x['key']):x for x in r['selected']}
        for k,(s,j,q) in rows.items():
            if q and q[0]==3:plans[k,s]=(R.Names(q).words,q)
        arms[name]=(r,rows,meta)
    pal,diag=P.fit(A,D,g,h,E,W,plans);out={}
    for name,(r,rows,meta) in arms.items():
        M={k:T.off(A,k) for k in E}
        for k,(s,j,q) in rows.items():
            if q and q[0]==3:
                x=next(v for v in pal[k] if v['scope']==s and v['source']==q)
            else:x=T.candidate(A,k,E[k],s,q,meta[k]['name'])
            assert x['gate']==j
            if 'edit' in meta[k]:x['edit']=meta[k]['edit']
            M[k]=x
        w,z,_,_=T.finalize(A,h,M);assert w.hex()==r['wire_hex']
        old=r['raw'];assert X.cmp(z[0],old[1])<=0 and X.cmp(old[0],z[1])<=0
        out[name]=M
    return out,dict(seconds=perf_counter()-t,palette_reused_rows=len(plans),palette_replay=diag)

def combine(A,arms,uniform):
    out={};stats=Counter();D=arms['direct_combined']
    for name,old in [*arms.items(),('fresh_simple',D)]:
        M={}
        for k,x in old.items():
            Q=uniform.get(k,())
            if name=='base_conditioned':Q=()
            elif name in ('lex_unconditioned','direct_combined'):Q=[v for v in Q if not v['scope']]
            y,u=T.best(A,k,[x,*Q]);M[k]=y;stats[name+'_unresolved']+=u
            if y is not x and y['gate']:stats[name+'_new_uniform_rows']+=1
        out[name]=M
    return out,dict(stats)
