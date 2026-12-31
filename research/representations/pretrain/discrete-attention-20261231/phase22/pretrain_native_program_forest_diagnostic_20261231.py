"""Exact finite topology expansion control for packed native forest."""
from dataclasses import replace
from fractions import Fraction as F
from collections import defaultdict
import sys,time,json
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M
import pretrain_native_shared_latent_20261231 as S
import pretrain_native_tree_inside_outside_20261231 as T
import pretrain_native_tree_tied_training_20261231 as R
import pretrain_native_program_forest_20261231 as O
MS=15000;MC=256

def expand(v,weights,providers):
    k=id(v);W=weights.get(k,tuple(a.weight for a in v.alternatives));out=[]
    for j,(a,w) in enumerate(zip(v.alternatives,W)):
        if not w:continue
        ev=tuple(v.evidence)+tuple(a.evidence)
        if a.provider is None:out.append((w,T.Leaf(a.prior,ev),{(k,j):1}))
        else:
            Q=providers.get((k,j),a.provider)
            # Separate recursive expansion calls give fresh independent
            # latent occurrence nodes even if templates are identical.
            A=expand(a.left,weights,providers);B=expand(a.right,weights,providers)
            for wa,x,dx in A:
                for wb,y,dy in B:
                    d=defaultdict(int);d[k,j]+=1
                    for G in (dx,dy):
                        for i,c in G.items():d[i]+=c
                    out.append((w*wa*wb,T.Branch(x,y,Q,ev),dict(d)))
    return out

def direct(v,weights,providers,cells=False):
    z=F(0);counts=defaultdict(F);pool=defaultdict(lambda:defaultdict(F));n=0
    for w,x,oc in expand(v,weights,providers):
        tree=T.TreeInference(x,max_states=MS,max_scc=MC);q=w*tree.evidence;z+=q;n+=1
        for k,c in oc.items():counts[k]+=q*c
        if cells and q:
            G,_,_=R.tree_counts(tree,lambda node:node.provider.wire_sha256)
            for k,D in G.items():
                for a,c in D.items():pool[k][a]+=q*c
    return z,{k:c/z for k,c in counts.items()},{k:{a:c/z for a,c in D.items()} for k,D in pool.items()},n

def run(w0,w1):
    start=time.perf_counter();P=N.Native.load(w0);Q=N.Native.load(w1)
    assert P.wire_sha256=='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
    assert Q.wire_sha256=='01c6e54531b8da08eb7973065ea27c53cce0fd2f3e9195f29e86aa228ac2e1d4'
    def leaf(x):return O.Template((O.Alternative(F(1),prior=M.Operand.fixed(x)),))
    A,B,K=leaf(b'1'),leaf(b'2'),leaf(b'7')
    H=O.Template((O.Alternative(F(1,2),prior=M.Operand.fixed(b'0')),
                  O.Alternative(F(1,2),provider=P,left=A,right=B)),
                 (T.event_potential(b'0','prefix'),))
    # first alternative independently calls H twice, second once.
    root=O.Template((O.Alternative(F(1,2),provider=Q,left=H,right=H),
                     O.Alternative(F(1,2),provider=P,left=H,right=K)),
                     (T.event_potential(b'1','whole'),))
    t=time.perf_counter();F0=O.Forest(root,max_states=MS,max_scc=MC);inside_s=time.perf_counter()-t
    t=time.perf_counter();counts,occ=F0.posterior_options();outside_s=time.perf_counter()-t
    assert F0.prior_occ[id(H)]==F(3,2)
    t=time.perf_counter();per=F0.posterior_cells();stats_s=time.perf_counter()-t
    pools=defaultdict(lambda:defaultdict(F))
    for (k,j),D in per.items():
        a=F0.nodes[k].alternatives[j]
        for c,w in D.items():pools[a.provider.wire_sha256][c]+=w
    t=time.perf_counter();z,dc,dp,n=direct(root,{}, {},True);direct_s=time.perf_counter()-t
    assert z==F0.evidence
    assert all(c==dc.get((id(v),j),0) for v in F0.order for j,c in enumerate(counts[id(v)]))
    assert {k:dict(v) for k,v in pools.items()}==dp
    J,hocc=F0.marginal(H);assert hocc==occ[id(H)] and J.evidence>0
    # Same finite ticket representation, denominator4 declared in grammar,
    # two ticket bytes change value but not length. Same provider noise byte.
    weights={id(H):(F(3,4),F(1,4))}
    ticket=lambda row:bytes(int(w*4) for w in row)
    assert all((w*4).denominator==1 for w in weights[id(H)])
    assert len(ticket(tuple(a.weight for a in H.alternatives)))==len(ticket(weights[id(H)]))
    PC=replace(P,noise=P.noise+1)
    providers=F0.tied_providers(lambda v,j,a:a.provider.wire_sha256,{P.wire_sha256:PC})
    terms=F0.joint_ratio_terms(weights,providers);lo=R.rational_jensen_lower(terms)
    cert=R.jensen_log_certificate(terms,0,term_cap=32)
    z1,d=F0.replay(weights,providers)
    zd,_,_,nd=direct(root,weights,providers,False)
    assert z1==zd and lo<=z1/z and (not cert['certified_improvement'] or z1>z)
    rows=[]
    for name,v in [('A',A),('B',B),('K',K),('H',H),('root',root)]:
        k=id(v);rows.append(dict(name=name,prior_expected_calls=str(F0.prior_occ[k]),posterior_occurrence_float=float(occ[k]),
            posterior_option_counts=[float(c) for c in counts[k]],inside=F0.ins[k].W.stats(),
            outside=F0.external[k].W.stats()))
    return dict(cp=[P.wire_sha256,Q.wire_sha256],templates=len(F0.order),expanded_topologies=n,
        evidence=str(z),evidence_float=float(z),exact_option_counts_match=True,exact_all_tied_cell_counts_match=True,
        templates_report=rows,tied_cell_groups=[dict(key=k,positive_events=len(D),expected_eos_float=float(sum(w for (s,u,y),w in D.items() if y==N.EOS))) for k,D in pools.items()],
        inside_s=inside_s,outside_options_s=outside_s,cell_stats_s=stats_s,expanded_direct_s=direct_s,
        joint_edit=dict(choice_tickets_before=ticket(tuple(a.weight for a in H.alternatives)).hex(),
            choice_tickets_after=ticket(weights[id(H)]).hex(),noise_before=P.noise,noise_after=PC.noise,
            code_delta_bits=0,exact_ratio=str(z1/z),ratio_float=float(z1/z),rational_lower_float=float(lo),
            certified_improvement=cert['certified_improvement'],jensen_interval_float=list(map(float,cert['jensen_interval'])),
            log_terms=cert['terms'],replay=d,expanded_topologies=nd,exact_replay_matches_full_expansion=True),
        wall_s=time.perf_counter()-start,
        scope='Structural finite latent-topology control of actual frozen channels, explicit independent template calls, no corpus fit, no arithmetic quality/throughput claim. Ticket bytes price unchanged only for these fixed-grid edited fields; grammar wire/prior not invented as global model.')
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))
