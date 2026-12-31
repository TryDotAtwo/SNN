"""Independent adapter controls for common column. No corpus load."""
from pretrain_architecture_common_column_20261231 import *
from types import SimpleNamespace
def actual_wmp_check(raw,load):
    import hashlib,time,json
    assert hashlib.sha256(raw).hexdigest()=='352624aee9a499ec6fb6e4811619cbe62b770f7b51308dbaeb2923d385a12e93'
    M=load(raw)
    # Constructed input-only API probe, not prior data nor task evaluation.
    table=b'name\tcount\na\t2\nb\t3\nc\t4\n';q=b'count a'
    P,b=M.distribution(q,table);N,z=finite_source(P);assert z+b==1
    st=time.perf_counter();B=markov_source(M.B);X=mixture_source((N,B),(z,b));prep=time.perf_counter()-st
    n=0;events={}
    for w in [b'',b'a',b'b',b'2',b'3',b'name',b'count',b'abc',b'\xff']:
        assert event_mass(X,'stop',w)==M.probability(q,table,w)
        assert event_mass(X,'prefix',w)==M.prefix(q,table,w);n+=2
        events['stop',w]=F(len(w)-1,3);events['prefix',w]=F(2-len(w),5)
    reward=sum(c*event_mass(X,k,w)for (k,w),c in events.items())
    assert SourceColumn(X).price(events)['reward']==reward;n+=1
    # One actual native program component, mixed with an infinite lexical
    # source in a *single heterogeneous distinct group*. Constructed outer
    # value-dependent/repeated transform program, not newly trained model.
    j=next(i for i,p in enumerate(M.P)if p[0]!='L');G=M.world(q,table)[j]
    Y,z0=finite_source(G);assert z0==1
    for w,v in G.items():assert Y.word(w)==v;n+=1
    Z=L.Source((F(1),),(F(1,2),),(((97,0,F(1,4)),(98,0,F(1,4))),))
    A=identity();T=Transform(0,(tuple((0,bytes([x]))for x in range(256)),),(b'!',));pred=Predicate(0,((1,)*256,(0,)*256),frozenset({1}))
    Np=(Node(((0,0),),(Case(F(0),(Edge(1,F(1),(Use(1),b':',Use(0,1))),)),Case(F(0),(Edge(1,F(1),(Use(0),b'=',Use(1),Use(0,1))),)))),Node((),(Case(F(1),()),)))
    Pg=Program((0,1),(Group((0,1),True),),Np,2,1);C=Column((Y,Z),Pg,(A,T),(pred,))
    ev={('prefix',b'a'):F(2),('prefix',b'b'):F(-3),('prefix',b'2'):F(1),('stop',b''):F(-1)}
    R=C.exact(ev)
    assert R['status']=='exact';n+=1
    U=C.exact(ev,enumeration_budget=16)
    if U['status']=='exact':assert U['reward']==R['reward']
    else:assert U['reward_interval'][0]<=R['reward']<=U['reward_interval'][1]
    n+=1
    return {'weight_sha256':hashlib.sha256(raw).hexdigest(),'weight_bytes':len(raw),'wmp_native_components':len(M.P),'native_output_values':len(G),'full_source_states':X.n,'full_source_arcs':sum(map(len,X.edges)),'adapter_prep_seconds':prep,'checks':n,'actual_full_signed_reward':str(reward),'composed_native_component_index':j,'composed_native_component_recipe':list(M.P[j]),'composed_reward':str(R['reward']),'composed_known_mass':str(U.get('known_mass',1)),'composed_interval':[str(x)for x in U.get('reward_interval',(R['reward'],R['reward']))],'scope':'constructed inputs, actual frozen CP provider only; no model refit or heldout quality'}
def archive_factor_check(Cmod,Fmod):
    # Existing exact old archive and genuinely free-output relation DAG
    # into same proper stochastic lexical source interface.
    from fractions import Fraction as F
    raw=b'ababa';W=Cmod.Weighted({97:[(0,0,F(2),())],98:[(0,0,F(1),())]},1,[])
    S=[Cmod.Source(W,(F(1),),(F(1),),5),Cmod.Source(W,(F(1),),(F(1),),3),Cmod.Source(W,(F(1),),(F(1),),0)]
    C=Cmod.Bindings(raw,S)
    A,z=archive_source(C,0);D=Cmod.source_map(raw,S[0]);assert z==sum(w[0]for w in D.values())
    n=0
    for w,v in D.items():assert A.word(w)==v[0]/z;n+=1
    r=[Fmod.concatfactor([97,98],0)];b,p,u=Fmod.derive_bounds(r,{0:5,1:3},{2});M=Fmod.MixedFactorCompiler(C,r,{2},b);M.build()
    X,zz=factor_source(M,2);assert zz==M.mass()[0];n+=1
    for a in [b'',b'a',b'ba',b'ab',b'abab',b'aaaa',b'\xff']:
        P=event_mass(X,'prefix',a)
        if not P:assert M.output(2,a) is None
        else:
            Q=M.output(2,a);assert Q[None]==event_mass(X,'stop',a)/P
            for x,p in Q.items():
                if x is not None:assert p==event_mass(X,'prefix',a+bytes([x]))/P
        n+=1
    return {'checks':n,'archive_source_states':A.n,'archive_partition':str(z),'mixed_factor_source_states':X.n,'mixed_factor_partition':str(zz),'new_output_mass_abab':str(X.word(b'abab'))}

if __name__=='__main__':
    import json,sys
    from pathlib import Path
    from pretrain_architecture_allspan_snapshot_20261231 import Weighted
    from pretrain_architecture_variable_binding_20261231 import Bindings,Source
    from pretrain_architecture_async_factor_20261231 import source_map,concatfactor
    from pretrain_architecture_mixed_binding_20261231 import MixedFactorCompiler,derive_bounds
    from multiworld_role_deploy import load
    Cmod=SimpleNamespace(Weighted=Weighted,Source=Source,Bindings=Bindings,source_map=source_map)
    Fmod=SimpleNamespace(concatfactor=concatfactor,derive_bounds=derive_bounds,MixedFactorCompiler=MixedFactorCompiler)
    print(json.dumps({'archive_factor':archive_factor_check(Cmod,Fmod),'wmp':actual_wmp_check(Path(sys.argv[1]).read_bytes(),load)},sort_keys=True,default=str))
