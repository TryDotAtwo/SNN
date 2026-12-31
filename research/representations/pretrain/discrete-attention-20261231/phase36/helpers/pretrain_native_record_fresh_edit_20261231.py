"""Exact tied empirical-ticket source-row neighborhood on the actual
selected conditional lexical sites. Each edit changes one source entry
at all emitted and excluded complete-name occurrences, with fresh
normalizer recomputed. Same source edits available to direct controls.
"""
from collections import Counter
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_fresh_deploy_20261231 as R
import pretrain_native_record_fresh_fit_20261231 as T

def empirical_rows(E,q):
    C=Counter(x.word for x in E if x.closed)
    if q.kind==1:
        if set(C)!=set(q.count) or any(F(c,sum(C.values()))!=q.word(w) for w,c in C.items()):raise ValueError('not empirical initial source')
        return C
    rows=[{} for _ in q.rows]
    for w,c in C.items():
        i=0
        for b in w:
            j,old=q.rows[i][b];z=rows[i].get(b,(j,0));rows[i][b]=j,z[1]+c;i=j
        rows[i][None]=rows[i].get(None,0)+c
    if R.rows_wire(rows)!=q.wire:raise ValueError('not empirical source')
    return rows

def moves(E,q):
    """All one-ticket transfers between existing outcomes in one
    empirical source row, no support birth. Zero outcomes are removed.
    Row ticket denominators are data-derived counts (before gcd encoding)."""
    C=empirical_rows(E,q);seen={q.wire};bad=0;out=[]
    if q.kind==1:
        for a in sorted(C):
            for b in sorted(C):
                if a==b:continue
                H=C.copy();H[a]-=1;H[b]+=1;w=R.category(H)
                if w not in seen:seen.add(w);out.append((w,(0,a.hex(),b.hex())))
    else:
        for i,D in enumerate(C):
            channels=tuple(sorted(D,key=lambda b:-1 if b is None else b))
            for a in channels:
                for b in channels:
                    if a==b:continue
                    Q=[dict(r) for r in C];d=Q[i]
                    for v,z in ((a,-1),(b,1)):
                        if v is None:
                            d[None]+=z
                            if not d[None]:del d[None]
                        else:
                            j,c=d[v];c+=z
                            if c:d[v]=j,c
                            else:del d[v]
                    w=R.rows_wire(Q)
                    if w in seen:continue
                    seen.add(w)
                    try:R.Names(w)
                    except ValueError:bad+=1;continue
                    out.append((w,(i,a,b)))
    return tuple(out),bad

def selected(A,C,arms):
    M={k:{} for k in arms}
    stats=Counter()
    for key,E in C.items():
        for k in M:
            if k=='base_conditioned':Q=[x for x in E if not x['source']]
            elif k=='lex_unconditioned':Q=[x for x in E if not x['scope']]
            elif k=='direct_combined':Q=[x for x in E if not x['source'] or not x['scope']]
            else:Q=E
            v,u=T.best(A,key,Q);M[k][key]=v;stats[k+'_unresolved_ranks']+=u
    return M,dict(stats)

def refine(A,head,E,arms,C):
    # Only actual positive conditional-law sites, not a new site sweep.
    keys=tuple(sorted(k for k,v in arms['fresh_all'].items() if v['gate'] and v['source'] and v['scope']))
    t=perf_counter();details=[];count=Counter()
    for key in keys:
        Q={}
        for arm in ('fresh_all','direct_combined','lex_unconditioned'):
            x=arms[arm][key]
            if x['source']:Q[x['source']]=x['name']
        if not any(not v['scope'] and v['source'] and v['gate'] for v in C[key]):
            # strongest empirical static direct witness even if below price.
            direct=[v for v in C[key] if not v['scope'] and v['source']]
            if direct:
                best=max(direct,key=lambda v:A.log(v['net'])[1]);Q[best['source']]=best['name']
        base_wires=set(x['source'] for x in C[key]);sc=[0,1]+([2] if E[key][0].scope[2] is not None else [])
        seen=set(base_wires)
        for source,name in Q.items():
            q=R.Names(source);menu,bad=moves(E[key],q)
            count['invalid_nonproper']+=bad;count['source_moves']+=len(menu)
            for w,edit in menu:
                if w in seen:continue
                seen.add(w);count['actual_distinct_moves']+=1
                for s in sc:
                    x=T.candidate(A,key,E[key],s,w,name+'+ticket')
                    x['edit']=edit;C[key].append(x);count['all_use_gate_fits']+=1
                    count['unresolved_gates']+=not x['gate_certified']
            details.append(dict(key=key,source_kind=q.kind,source_records=q.row_records,states=q.states,
                                initial_source_bytes=len(source),menu=len(menu),nonproper=bad))
    M,diag=selected(A,C,arms)
    return M,dict(stats=dict(count)|diag,details=details,seconds=perf_counter()-t)
