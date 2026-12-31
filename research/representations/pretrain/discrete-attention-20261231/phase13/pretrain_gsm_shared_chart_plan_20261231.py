"""Reproduce the deterministic actual TRAIN backend comparison.
Requires the same immutable root files as the main diagnostic. No fit/test.
"""
import time
import gsm_compose as Root
import pretrain_shared_operator_chart_20261231 as C
from pretrain_gsm_shared_chart_diagnostic_20261231 import native_ops,load

def run():
    _,_,changed=load()
    rec=changed[(b'=',b'>')]
    U=sorted(set((r[-2],r[-1]) for r in rec))
    ids=sorted(set(i for _,s in U for i in s))
    configs=[];direct=[]
    for rank in Root.ranks_all(ids):
        for right in (False,True):
            configs.append(C.Config({i:i for i in ids},dict(rank),{i:'R' if right else 'L' for i in ids}))
            direct.append((rank,right))
    ops=native_ops();P=C.PlanBank(configs,ops)
    t=time.perf_counter()
    baseline=[[Root.fold(x,s,*r) for r in direct] for x,s in U]
    direct_s=time.perf_counter()-t
    t=time.perf_counter()
    for _,s in U:P.scope(s)
    scope_s=time.perf_counter()-t
    t=time.perf_counter();rc=0
    for (x,s),T in zip(U,baseline):
        out=[None]*len(configs)
        for g in P.scope(s):
            v=Root.fold(x,s,*direct[g[0]]);rc+=1
            for i in g:out[i]=v
        assert out==T
    scope_eval_s=time.perf_counter()-t
    t=time.perf_counter()
    seq={s:x for x,s in U}
    for s,x in seq.items():P.compile(C.Expr(x,s))
    plan_s=time.perf_counter()-t
    t=time.perf_counter();pc=0
    for (x,s),T in zip(U,baseline):
        d,n=P.evaluate(C.Expr(x,s));pc+=n
        out=[next(iter(v))[1] for v in d]
        assert out==T and all(len(v)==1 and sum(v.values())==1 for v in d)
    plan_eval_s=time.perf_counter()-t
    return dict(unique_exprs=len(U),configs=len(configs),scope_sets=len(P.scopes),sequence_shapes=len(P.plans),
            total_exact_outputs=len(U)*len(configs),scope_calls=rc,plan_calls=pc,
            direct_s=direct_s,scope_compile_s=scope_s,scope_eval_s=scope_eval_s,
            plan_compile_s=plan_s,plan_eval_s=plan_eval_s,all_exact_equal=True)

if __name__=='__main__':
    import json
    print(json.dumps(run()))
