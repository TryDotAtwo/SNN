from fractions import Fraction
import json,math,itertools
def oracle_fixture():
    import raw_synthesis as a
    docs=[b'AA b A AA b A A b A A',b'BC a BC BC a BC B',b'Axx A Axx A Axx']
    Ds=[[(32,), (65,)],[(32,)]];dom=[('h',0),('h',1),('t',0)];tags=1;slots=2;cost=2;D=4
    scorecount=0;best0=None;runs=[]
    for masks in Ds:
        bg=[[1/256]*len(d) for d in docs]
        cp,meta=a.fit(docs,bg,slots=slots,native_tags=tags,max_reads=cost,max_fronts=len(masks),
                     denominator=D,supplied_masks=masks)
        # Build all literal ASTs regardless of native support, direct byte-level counterfactual.
        by=[list(dom)]
        for c in range(1,cost+1):
            by.append([('g',u,v) for i in range(c) for u in by[i] for v in by[c-1-i]])
        best=Fraction(1)
        for ds in masks:
            for w in a.native_writes(slots,tags):
                for tree in itertools.chain.from_iterable(by):
                    cc={'off':False,'denominator':4,'weight':1,'op':{'delimiters':list(ds),'writes':[w],'read':tree}}
                    h=m=0
                    for doc,q in zip(docs,bg):
                        ll,eligible,hits=a.logprobs(cc,doc,q,True);h+=hits;m+=eligible-hits
                    for j in range(1,D):
                        mx=Fraction(D+255*j,D)**h*Fraction(D-j,D)**m
                        best=max(best,mx);scorecount+=1
        h=m=0
        for doc,q in zip(docs,bg):
            ll,e,z=a.logprobs(cp,doc,q,True);h+=z;m+=e-z
        j=cp['weight'];actual=Fraction(D+255*j,D)**h*Fraction(D-j,D)**m
        assert actual==best
        runs.append(dict(training_nats=meta['train_gain_nats'],weight=j,raw_ast=(cp.get('op') or {}).get('read'),ratio_matches_exact=True))
    return dict(full_candidate_gate_cost_scores=scorecount,cases=runs)
print(json.dumps(oracle_fixture()))
from raw_synthesis import fit,logprobs
import math,json
D=[b'AB A AB B AB AB',b'R R e R',b'bee B bee B'];q=lambda docs:[[1/256]*len(d) for d in docs]; R=D[:1]*3+D[2:]*2;kw=dict(slots=2,native_tags=1,max_reads=2,max_fronts=2,denominator=4);a,ma=fit(D,q(D),**kw,doc_weights=[3,0,2]);b,mb=fit(R,q(R),**kw);assert abs(ma['train_gain_nats']-mb['train_gain_nats'])<1e-10;assert a==b;print('Weighted integer replicate equivalence:',ma['train_gain_nats'],a)
