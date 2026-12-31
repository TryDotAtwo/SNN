"""One source-only exact neutral lift control of actual root SYG1 ABI.
Same constructed six-rule syntax as typed_interface_control. No raw/CP
read from experiment paths."""
from fractions import Fraction as F
from itertools import product
from time import perf_counter
import json,random,base64
from hashlib import sha256
from phase75_sync_inside import Inside,WeightedModel
from phase75_sync_grammar import Rule,Model
from phase75_root_type_guard import GuardedModel,Typed
from typed_interface_forest import Observation,eventmass
from edge_interface_kernel import slot_order,relation_from_guard
from edge_interface_deploy import EdgeModel,DirectModel,compile_guard,compile_relation,sample,named_state
from edge_interface_train import TiedShape,EdgeLearn
def run():
    t=perf_counter();rules=tuple(sorted((Rule((b"x",),(b"a",)),Rule((b"x",),(b"b",)),Rule((b"xx",),(b"c",)),
        Rule((b"(",0,b")"),(0,0)),Rule((b"[",0,1,2,b"]"),(2,b"|",0,1,2)),
        Rule((b"{",*range(7),b"}"),(6,b".",0,3,6))),key=Rule.wire))
    M=WeightedModel(Model(b'UNIFORM257',b'\n',tuple(r.wire()for r in rules),(1,1)),tuple(1+(j%2)for j in range(len(rules))))
    arity=tuple(r.arity for r in rules);S=slot_order(arity);n=len(rules);m=len(S)
    # One relation with overlapping support rectangles (not strict
    # equality). Three distinct column rays; third is sum of first two.
    # No selection based on outcomes; necessary hull branch exercise.
    D={s:tuple(j for j in range(n)if j%3==1-(i%2))for i,s in enumerate(S)}
    G=GuardedModel(M,D);R=relation_from_guard(G)
    M0,w0,meta=compile_guard(G,max_entries=m*n,lp_records=None,lp_pivots=None,retain_offers=True)
    alternatives=meta.pop('models');checks=0
    # Real root Typed, all complete/censor onsets and arbitrary queries.
    P=Inside(rules,M.weights,32*1024*1024,60);T=Typed(P,G.forbidden)
    Q=( (b'(x)',b'aa'),(b'(x)',b'bb'),(b'(x)',b'ab'),
        (b'[xxx]',b'a|aba'),(b'[xxxx]',b'a|caa'),
        (b'{xxxxxxxx}',b'b.cab'),(b'xx',b'c'),(b'z',b'a') )
    tape=b'(x)\naa\n\n[xxx]\na|aba\n\n'
    old,mo=G.table(tape,32*1024*1024,60);assert not mo['unresolved']
    rows=[];hull=None
    for name,M1,w in alternatives:
        if isinstance(M1,GuardedModel):continue
        if isinstance(M1,DirectModel):D0=DirectModel.read(w)
        else:D0=EdgeModel.read(w)
        assert D0.wire()==w;checks+=1
        I=M1.inside(32*1024*1024,60)
        for x,y in Q:
            assert I.partition(x)==sum(T.query(x).values());checks+=1
            assert I.joint(x,y)==sum(T.query(x,y).values());checks+=1
            for p in range(len(y)+1):
                assert I.joint(x,y[:p],True)==sum(T.query(x,y[:p],True).values());checks+=1
        W,mi=M1.table(tape,32*1024*1024,60);assert W==old and not mi['unresolved'];checks+=1
        rows.append(dict(name=name,bytes=len(w),work=I.report(),named_state=named_state(I)))
        if isinstance(M1,EdgeModel) and M1.net.k==2:hull=M1
    # Row rays can realize the identical factor, so canonical wire
    # deduplication need not retain a separately named hull offer.
    assert hull is not None and hull.net.k==2 and meta['lp']['restricted_extreme_certificate'];checks+=1
    # Local signed-default arithmetic on actual valid complete child
    # message, independent of the sparse observed query support above.
    U=DirectModel(M,R).inside(32*1024*1024,60).B;j=next(i for i,v in enumerate(arity)if v==1)
    a=U.off[j];v=tuple(M.weights)+(sum(M.weights),);z=U.scalar(j,(v,))
    assert z==M.weights[j]*sum(p*w for p,w in zip(R[a],M.weights)) and U.default_reads==1;checks+=1
    # Refused dense preparation must keep exact original legacy wire.
    gm,gw,st=compile_guard(G,max_entries=m*n-1);assert gm is G and gw==G.wire()and st['selected']=='legacy_SYG1';checks+=1
    # Same actual numeric relation with unequal root-rule scaling.
    # Overlaps must reproduce numeric weights, not just support.
    R1=tuple(tuple(p*F(j+1,j+2)for j,p in enumerate(row))for row in R)
    mm,ww,met1=compile_relation(M,R1,max_entries=m*n,lp_records=None,lp_pivots=None,retain_offers=True)
    offer1=met1.pop('models');I0=DirectModel(M,R1).inside(32*1024*1024,60)
    for name,M1,w in offer1:
        I1=M1.inside(32*1024*1024,60)
        for x,y in Q:
            assert I1.partition(x)==I0.partition(x)and I1.joint(x,y)==I0.joint(x,y);checks+=2
    I=hull.inside(32*1024*1024,60);plan,pstats=sample(I,b'{xxxxxxxx}',random.Random(0).randrange,2*len(b'{xxxxxxxx}')-1)
    if plan:
        y=plan.materialize();assert I.joint(b'{xxxxxxxx}',y)>0;checks+=1
    # Exact finite support-birth edit with real shared row groups.
    TS,RR=TiedShape.from_model(hull);assert TiedShape.read(TS.wire(RR))==(TS,RR);checks+=1
    opts=[[v]for v in RR];g=next(i for i,v in enumerate(RR)if 0 in v)
    rr=list(RR[g]);rr[rr.index(0)]=F(1,2);opts[g].append(tuple(rr))
    O=tuple(Observation(x,y,False,F(1,257**(len(y)+1)),F(1,2))for x,y in Q)+(
          Observation(b'[xxxx]',b'a|',True,F(1,257**2),F(1,2)),)
    L=EdgeLearn(P,TS,opts,O);r,w,ls=L.select();bd,dd,dw=L.direct(max_models=2)
    assert r['certified']and r['mass']==bd and r['assignment']==dd and w==dw;checks+=1
    from latent_symbolic_mdl import ScoreCompare
    sv,_=L.valuation((0,)*len(opts));seedmass=L.mass(sv);seedwire=TS.wire(RR);paid=ScoreCompare().cmp(r['mass'],len(w),seedmass,len(seedwire));assert paid>=0
    for d in product(*(range(len(v))for v in opts)):
        V,_=L.valuation(d);I2=TS.factor(L.rows(d)).inside(32*1024*1024,60);v=F(1)
        for o in O:v*=eventmass(I2.partition(o.x),I2.joint(o.x,o.y,o.prefix),o)**o.n
        assert v==L.mass(V);checks+=1
    print(json.dumps(dict(checks=checks,source_rules=n,source_slots=m,exact_binary_guard_bytes=len(G.wire()),binary=meta,
        binary_replay=rows,numeric=met1,selected_free_sample=pstats,shared_row_model_bytes=len(TS.wire(RR)),shared_rows=TS.groups,
        shared_edited_group_occurrences=TS.mapping.count(g),shared_row_choices=len(opts[g]),shared_seed_cp_bytes=len(seedwire),shared_score_gain_bits=__import__('math').log2(r['mass']/seedmass),shared_paid_sign=paid,shared_selected_cp_bytes=len(w),shared_selected_assignment=r['assignment'],
        shared_selected_sha256=sha256(w).hexdigest(),shared_selected_cp_b64=base64.b64encode(w).decode(),learning=ls,
        source=P.stats(),seconds=perf_counter()-t),default=str))
if __name__=='__main__':run()
