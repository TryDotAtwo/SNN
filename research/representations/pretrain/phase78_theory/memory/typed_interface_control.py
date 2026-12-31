"""ONE source-only interoperability/decision control using SYN2 Rule/Inside
and the previously audited projective graph. No corpus/old CP input."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from time import perf_counter
from hashlib import sha256
import json,base64
from phase75_sync_inside import Inside,WeightedModel
from phase75_sync_grammar import Rule,Model
from typed_interface_bank import Shape,Bank,Nat,Direct,tensor,tensorwire,readtensor,graph_fold
from typed_interface_forest import TypedInside,Observation,Learn,eventmass
from typed_interface_identify import three_view
from typed_interface_deploy import TypedModel,Plan,sample
from latent_symbolic_decision import Arena
from latent_symbolic_mdl import ScoreCompare
from latent_capture_factor import Work,uv
def run():
    t0=perf_counter()
    rules=tuple(sorted((Rule((b"x",),(b"a",)),Rule((b"x",),(b"b",)),Rule((b"xx",),(b"c",)),
        Rule((b"(",0,b")"),(0,0)),
        Rule((b"[",0,1,2,b"]"),(2,b"|",0,1,2)),
        Rule((b"{",*range(7),b"}"),(6,b".",0,3,6))),key=Rule.wire))
    grammar=Model(b'UNIFORM257',b'\n',tuple(r.wire()for r in rules),(1,1));gw=grammar.wire()
    prefix=b'STY1'+uv(len(gw))+gw
    P=Inside(rules,(1,)*len(rules),32*1024*1024,60)
    sh=Shape(2,2,tuple(r.arity for r in rules))
    R=[(1,1),(1,2),(2,1,1,1),(1,1,1,3)]
    for r in rules:
        if r.Y==(b'a',):R.extend(((3,1),(0,1)))
        elif r.Y==(b'b',):R.extend(((0,0),(2,3)))
        elif r.Y==(b'c',):R.extend(((1,0),(1,1)))
        else:R.extend(((1,2),(2,1)))
    R=tuple(R);w=sh.wire(R);assert Shape.read(w)==(sh,R)
    B=Bank(sh,Nat,R);I=TypedInside(P,B)
    tw=tensorwire(sh,R,512);Dsh,Dr,Dt=readtensor(tw);D=Direct(Dsh,Dr,Dt);J=TypedInside(P,D)
    queries=( (b'(x)',b'aa'),(b'(x)',b'bb'),(b'(x)',b'ab'),
        (b'[xxx]',b'a|aba'),(b'[xxx]',b'b|abb'),(b'[xxxx]',b'a|caa'),
        (b'{xxxxxxx}',b'a.ab a'.replace(b' ',b'')),(b'{xxxxxxxx}',b'b.cab'),
        (b'{xxxxxxxx}',b'b.ca'),(b'xx',b'c'),(b'z',b'a') )
    checks=0
    for x,y in queries:
        assert I.total(x)==J.total(x);checks+=sh.k
        for j in range(len(y)+1):
            assert I.event(x,y[:j],True)==J.event(x,y[:j],True);checks+=sh.k
        assert I.event(x,y)==J.event(x,y);checks+=sh.k
    chain_matched=I.report();direct_matched=J.report()
    # Independent output enumeration with one value per sampled child.
    # Certifies stopped laws/prefix marginals, including repeated output
    # uses and all input ambiguity, without reading stored examples.
    from functools import lru_cache
    tensors={r:tensor(sh,R,r,512)[0]for r in range(len(rules))}
    @lru_cache(None)
    def brute(x,t):
        V=defaultdict(int)
        for r,C in P.node(x).derivations:
            for U in product(range(sh.k),repeat=len(C)):
                a=tensors[r][t,U]
                if not a:continue
                for L in product(*(tuple(brute(c,u).items())for c,u in zip(C,U))):
                    y=rules[r].apply(tuple(z for z,v in L),100);p=a
                    for z,v in L:p*=v
                    V[y]+=p
        return dict(V)
    x=b'[xxxx]';V=defaultdict(int)
    for t in range(sh.k):
        bt=brute(x,t);assert sum(bt.values())==I.total(x)[t];checks+=1
        for y,v in bt.items():
            assert I.event(x,y)[t]==v;checks+=1;V[y]+=R[0][t]*v
    Z=I.partition(x);assert sum(V.values())==Z;checks+=1
    for y in tuple(sorted(set(y[:j]for y in V for j in range(len(y)+1)))):
        assert I.joint(x,y,True)==sum(v for z,v in V.items()if z.startswith(y));checks+=1
    # Full native checkpoint and exact selected recipe, with cap refusal
    # retaining the selected plan (not rejecting sampled long outputs).
    import random
    M=TypedModel(grammar,sh,R);assert TypedModel.read(M.wire()).wire()==M.wire()==prefix+w;checks+=1
    plan,sp=sample(I,b'{xxxxxxxx}',random.Random(0).randrange,max_plan_nodes=2*len(b'{xxxxxxxx}')-1)
    assert plan and Plan.read(plan.wire(),rules)==plan;checks+=1
    y=plan.materialize(plan.length());assert I.joint(b'{xxxxxxxx}',y)>0 and len(y)==plan.length();checks+=1
    from latent_capture_factor import Refused
    refused=False
    try:plan.materialize(plan.length()-1)
    except Refused:refused=True
    assert refused and plan.materialize()==y;checks+=1
    # Actual SYN2 native launch ABI parity in its scalar specialization.
    sx=((1,),)*(3+len(rules));smodel=TypedModel(grammar,Shape(1,1,sh.arity),sx)
    sample_tape=b'(x)\naa\n\n[xxx]\na|aba\n\n'
    v0,meta0=WeightedModel(grammar,(1,)*len(rules)).table(sample_tape,32*1024*1024,60)
    v1,meta1=smodel.table(sample_tape,32*1024*1024,60)
    assert v0==v1 and not meta0['unresolved'] and not meta1['unresolved'];checks+=1
    # Actual shared-type graph, two different child instances share their
    # type but each observed likelihood appears once. Explicit alias
    # constraint cross-check; same sampled child would instead use a
    # joint constraint once, with other uses all-one.
    r=next(j for j,z in enumerate(rules)if z.arity==3)
    C=(I.event(b'x',b'a'),I.event(b'x',b'b'),I.event(b'x',b'b'))
    A=Arena((1,));W=Work();AB=Bank(sh,A,tuple(tuple(A.const(v)for v in z)for z in R))
    VC=tuple(tuple(A.const(v)for v in z)for z in C)
    v,G=graph_fold(AB,r,VC,work=W);assert tuple(A.eval(z,(0,))for z in v)==B.fold(r,C);checks+=sh.k
    a,G=graph_fold(AB,r,VC,(0,1,0),work=W,retain=(0,));V0=[]
    td=tensors[r]
    for t in range(sh.k):
        q=0
        for u,v0 in product(range(sh.k),repeat=2):
            q+=td[t,(u,v0,u)]*C[0][u]*C[1][v0]*C[2][u]
        V0.append(q)
    assert tuple(A.eval(z,(0,))for z in a)==tuple(V0);checks+=sh.k
    gmeta=G.report()if G is not None else None
    if G is not None:
        from latent_projective_graph import Graph
        G2=Graph.load(G.wire());assert G2.wire()==G.wire();checks+=1
    # Joint population probe for SAME latent type reused across three
    # messages. Exact inferred views recover the known source arm up to
    # permutation, not a finite-sample estimate or raw parse discovery.
    P0=tuple(tuple(F(I.event(b'x',u)[t],I.total(b'x')[t])for t in range(sh.k))for u in (b'a',b'b'))
    prior=tuple(F(v,sum(R[0]))for v in R[0])
    T=tuple(tuple(tuple(sum(prior[t]*P0[i][t]*P0[j][t]*P0[l][t]for t in range(sh.k))for l in range(2))for j in range(2))for i in range(2))
    recover=three_view(T,max_cells=8);assert recover['certified']and recover['rank']==2
    target=tuple(sorted((prior[t],*(P0[i][t]for i in range(2)))for t in range(2)))
    actual=tuple(sorted((recover['prior'][t],*(recover['views'][0][i][t]for i in range(2)))for t in range(2)))
    assert actual==target;checks+=1
    # Complete row edit menu; retain zero baseline coefficient births
    # and inputs that can become unsupported. Fixed proper uniform raw
    # fallback. Small exhaustive candidate parity is a correctness check.
    opts=[[v]for v in R];opts[0].append((1,0));opts[2].append((1,2,2,1))
    j=next(i for i,z in enumerate(rules)if z.Y==(b'b',));opts[sh.start(j,0)].append((1,0))
    j=next(i for i,z in enumerate(rules)if z.Y==(b'c',));opts[sh.start(j,0)].append((0,0));opts[sh.start(j,1)].append((0,0))
    O=tuple(Observation(x,y,False,F(1,257**(len(y)+1)),F(1,2))for x,y in queries[:7])+(
        Observation(b'[xxxx]',b'a|',True,F(1,257**2),F(1,2)),
        Observation(b'xx',b'c',False,F(1,257**2),F(1,2)),
        Observation(b'z',b'a',False,F(1,257**2),F(1,2)))
    L=Learn(P,sh,opts,O)
    fit,wire,dd,evalu=L.select(prefix=prefix);direct,wd=L.direct(prefix=prefix,max_models=32)
    assert fit['certified']and direct['certified']and fit['mass']==direct['mass']and fit['assignment']==direct['assignment']and wire==wd
    checks+=3
    # Reference full positive scalar rule-weight bank, same actual
    # SYN2 full codec, all per-rule offers 1 or 2, not a fake zero fee.
    scalar=Shape(1,1,sh.arity);s0=((1,),)*(3+len(rules));C0=ScoreCompare();best=None;scalar_ops=0
    for W0 in product((1,2),repeat=len(rules)):
        M=WeightedModel(grammar,W0);w0=M.wire()
        V=((1,),)*3+tuple((v,)for v in W0);b=Bank(scalar,Nat,V);i=TypedInside(P,b);p=F(1)
        for o in O:p*=eventmass(i.partition(o.x),i.joint(o.x,o.y,o.prefix),o)**o.n
        scalar_ops+=b.muls
        cmp=1 if best is None else C0.cmp(p,len(w0),best[0],len(best[1]))
        if cmp>0 or cmp==0 and(len(w0),w0)<(len(best[1]),best[1]):best=(p,w0,W0)
    cmp=C0.cmp(fit['mass'],len(wire),best[0],len(best[1]))
    val,_=L.evaluate((0,)*len(opts));Gd,ad=L.credit(val)
    # Exact signed raw score derivative independent polynomial product
    # comparison to rowwise local primitive derivative; numerator and Z
    # both included, positive event support and exact all-use.
    # No finite-difference approximation claimed. Direct exact reverse
    # expected counts for a positive syntax root are nonnegative.
    first=L.roots[0][0];post,_=L.posterior(val,first)
    assert all(p>=0 for p in post.values());checks+=1
    print(json.dumps(dict(parity_checks=checks,grammar_wire_bytes=len(gw),typed_bank_bytes=len(w),explicit_tensor_bytes=len(tw),
      typed_complete_cp_bytes=len(prefix)+len(w),direct_complete_cp_bytes=len(prefix)+len(tw),
      chain_matched=chain_matched,direct_table_matched=direct_matched,chain_extra_checks=I.report(),sample=sp,actual_full_output_words=len(V),shared_graph=gmeta,shared_graph_work=W.report(),
      population_rank=recover['rank'],population_trials=recover['tries'],population_cells=recover['joint_cells'],
      menu_models=direct['models'],compiled=L.C.report(),typed_compile=L.compile,dd=dd,dp_nodes=fit['dp_nodes'],dp_edges=fit['edges'],
      typed_direct_scalar_ops=direct['scalar_ops'],typed_selected_cp_bytes=len(wire),typed_selected_sha256=sha256(wire).hexdigest(),
      typed_selected_cp_b64=base64.b64encode(wire).decode(),typed_score_bits=-__import__('math').log2(fit['mass']),
      scalar_best_cp_bytes=len(best[1]),scalar_best_score_bits=-__import__('math').log2(best[0]),scalar_models=2**len(rules),scalar_ops=scalar_ops,
      typed_vs_scalar_paid_sign=cmp,typed_gradient_entries=len(Gd),posterior_entries=len(post),adjoint=ad,source=P.stats(),seconds=perf_counter()-t0),default=str))
if __name__=='__main__':run()
