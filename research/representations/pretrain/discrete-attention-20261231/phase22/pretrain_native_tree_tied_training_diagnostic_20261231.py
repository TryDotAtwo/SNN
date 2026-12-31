"""Exact tied training controls on unchanged frozen native providers."""
from dataclasses import replace
from fractions import Fraction as F
import time,json,sys
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M
import pretrain_native_shared_latent_20261231 as S
import pretrain_native_tree_inside_outside_20261231 as T
import pretrain_native_tree_tied_training_20261231 as R
MS=10000;MC=256

def run(w0,w1):
    start=time.perf_counter();P=N.Native.load(w0);Q=N.Native.load(w1)
    assert P.wire_sha256=='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
    assert Q.wire_sha256=='01c6e54531b8da08eb7973065ea27c53cce0fd2f3e9195f29e86aa228ac2e1d4'
    # Fully observed single channel with fixed operands: counts must be
    # exactly integer path occurrences including EOS cell.
    a,b,z=b'12',b'4',b'1'
    c,e,d=R.local_counts(M.Operand.fixed(a),M.Operand.fixed(b),P,T.event_potential(z,'whole'),max_states=MS,max_scc=MC)
    U=N.pair_views(a,b,P.orientation);s=0;exp={}
    for t,y in enumerate(tuple(z[::-1] if P.orientation&4 else z)+(N.EOS,)):
        u=U[t] if t<len(U) else N.PP;key=(s,u,y);s,_=P.cell(s,u);exp[key]=exp.get(key,0)+1
    assert c==exp and e==P.likelihood(a,b,z)
    def leaf(x):return T.Leaf(M.Operand.fixed(x))
    def make(PC,QC):
        A=T.Branch(leaf(b'1'),leaf(b'2'),PC)
        B=T.Branch(leaf(b'3'),leaf(b'4'),QC)
        H=T.Branch(A,B,QC,(T.event_potential(b'0','prefix'),))
        return T.Branch(H,leaf(b'7'),PC,(T.event_potential(b'1','whole'),))
    # All trainable occurrences explicit branches. P twice, Q twice.
    root=make(P,Q);tree=T.TreeInference(root,max_states=MS,max_scc=MC)
    tie=lambda n: n.provider.wire_sha256
    t=time.perf_counter();pools,providers,rd=R.tree_counts(tree,tie);count_s=time.perf_counter()-t
    for k,L in pools.items():assert sum(w for (s,u,y),w in L.items() if y==N.EOS)==2
    reports=[]
    for n,(_,k,d) in zip([n for n in tree.nodes.values() if isinstance(n,T.Branch)],rd):
        if n is root:assert F(d['expected_steps'])==2 # whole raw one byte plus EOS
        reports.append(dict(group=k,root=n is root,graph=d['graph'],positive_events=d['positive_events'],
                            expected_steps_float=float(F(d['expected_steps'])),completion=d['completion'],visits=d['visits'],wall_s=d['wall_s']))
    results=[]
    for delta in (-1,1):
        PC=replace(P,noise=P.noise+delta) # same layout header byte, diagnostic only
        repl={P.wire_sha256:PC};terms=R.ratio_terms(tree,tie,pools,repl)
        lo=R.rational_jensen_lower(terms)
        t=time.perf_counter();cert=R.jensen_log_certificate(terms,0,term_cap=32);cert_s=time.perf_counter()-t
        Z,replay=R.tied_replay(tree,tie,repl)
        # Full independent reconstruction of proposed finite tree.
        tc=time.perf_counter();Z2=T.TreeInference(make(PC,Q),max_states=MS,max_scc=MC).evidence;full_s=time.perf_counter()-tc
        assert Z==Z2 and lo<=Z/tree.evidence
        if cert['certified_improvement']:assert Z>tree.evidence
        results.append(dict(noise_before=P.noise,noise_after=PC.noise,code_bits_delta=0,
            exact_ratio=str(Z/tree.evidence),ratio_float=float(Z/tree.evidence),rational_lower_float=float(lo),
            certified_improvement=cert['certified_improvement'],jensen_interval_float=list(map(float,cert['jensen_interval'])),
            log_series_terms=cert['terms'],cert_s=cert_s,replay_s=replay['wall_s'],full_rebuild_s=full_s,
            recomputed_branches=replay['recomputed_branches'],reused_nodes=replay['reused_nodes'],
            ratio_terms=len(terms),replay_equals_full=True))
    return dict(cp=[P.wire_sha256,Q.wire_sha256],single_fixed_counts=dict(
        integer_path_exact=True,events=[list(a)+[w] for a,w in exp.items()],evidence=str(e)),
        full_tree_evidence=str(tree.evidence),full_tree_evidence_float=float(tree.evidence),
        count_groups=[dict(key=k,explicit_uses=2,positive_cells=len(L),
            expected_total_steps_float=float(sum(L.values())),expected_eos=2) for k,L in pools.items()],
        count_reports=reports,count_s=count_s,edits=results,wall_s=time.perf_counter()-start,
        scope='Exact full tied edit acceptance vs reconstruction on one conditional mixed tree; noise byte changes strictly diagnostic, no data training or quality claim. Code delta0 corresponds to same fixed-size header byte, no new frozen CP.')
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))
