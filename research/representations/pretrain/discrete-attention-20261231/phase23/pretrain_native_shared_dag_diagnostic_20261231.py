"""Actual shared-latent DAG exact cutset comparator and count checks."""
from fractions import Fraction as F
from collections import defaultdict
import itertools,time,json,sys
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M
import pretrain_native_shared_latent_20261231 as S
import pretrain_native_tree_inside_outside_20261231 as T
import pretrain_native_tree_tied_training_20261231 as R
import pretrain_native_shared_dag_20261231 as D
MS=12000;MC=256;MP=100000

def length_cap(k):
    n=k+1
    W=C.WA((F(1),)+(F(0),)*(n-1),tuple(tuple((a,i+1,F(1)) for a in N.ABC[:-1]) for i in range(k))+((),),
           (F(1),)*n)
    return S.Potential(W,False)

def dag(P,Q,k=None):
    a=D.Source(M.Operand.fixed(b'1'));b=D.Source(M.Operand.fixed(b'2'))
    x=D.Compute(a,b,P,() if k is None else (length_cap(k),))
    # Same X in both Q15 slots => equal lengths, prepad is irrelevant.
    y=D.Compute(x,x,Q,(T.event_potential(b'0','prefix'),))
    r=D.Compute(y,x,P,(T.event_potential(b'1','whole'),))
    return x,y,r

def conditional_tree(P,Q,x):
    def leaf(s):return T.Leaf(M.Operand.fixed(s))
    Y=T.Branch(leaf(x),leaf(x),Q,(T.event_potential(b'0','prefix'),))
    R0=T.Branch(Y,leaf(x),P,(T.event_potential(b'1','whole'),))
    return T.TreeInference(R0,max_states=MS,max_scc=MC)

def run(w0,w1):
    start=time.perf_counter();P=N.Native.load(w0);Q=N.Native.load(w1)
    assert P.wire_sha256=='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
    assert Q.wire_sha256=='01c6e54531b8da08eb7973065ea27c53cce0fd2f3e9195f29e86aa228ac2e1d4'
    x,y,r=dag(P,Q)
    full=D.Synchronized([r],target=x,annotate=True,max_states=MS,max_partial=MP,max_scc=MC)
    t=time.perf_counter();FV,fd=full.target_joint();FC,fcd=full.tied_counts(lambda n:n.provider.wire_sha256)
    full_post_s=time.perf_counter()-t
    for p,n in [(P,2),(Q,1)]:assert sum(w for (s,u,a),w in FC[p.wire_sha256].items() if a==N.EOS)==n
    k=1;x1,y1,r1=dag(P,Q,k)
    cut=D.Synchronized([r1],target=x1,annotate=True,max_states=MS,max_partial=MP,max_scc=MC)
    V,vd=cut.target_joint();CC,ccd=cut.tied_counts(lambda n:n.provider.wire_sha256)
    xs=[b'']+[bytes([a]) for a in N.ABC[:-1]];ret=F(0);total=F(0);Dpool=defaultdict(lambda:defaultdict(F));t=time.perf_counter()
    for a in xs:
        px=P.likelihood(b'1',b'2',a);ret+=px
        T0=conditional_tree(P,Q,a);w=px*T0.evidence;total+=w
        assert V.joint_value(a)==FV.joint_value(a)==w
        if not w:continue
        G,_,_=R.tree_counts(T0,lambda n:n.provider.wire_sha256)
        c,z,_=R.local_counts(M.Operand.fixed(b'1'),M.Operand.fixed(b'2'),P,T.event_potential(a,'whole'),max_states=MS,max_scc=MC)
        assert z==px
        for key,value in c.items():Dpool[P.wire_sha256][key]+=w*value
        for key,L in G.items():
            for c,value in L.items():Dpool[key][c]+=w*value
    direct_s=time.perf_counter()-t
    assert total==cut.evidence and total<=full.evidence<=total+1-ret
    assert {key:{a:w/total for a,w in L.items()} for key,L in Dpool.items()}==CC
    # Incorrect alternative: replace each X use by independent fresh draw.
    def fresh():return T.Leaf(M.Operand.native(P,b'1',b'2'))
    badY=T.Branch(fresh(),fresh(),Q,(T.event_potential(b'0','prefix'),))
    badR=T.Branch(badY,fresh(),P,(T.event_potential(b'1','whole'),))
    wrong=T.TreeInference(badR,max_states=MS,max_scc=MC).evidence
    assert wrong!=full.evidence
    # Incompatible nonalias prepad must be rejected, not silently postpad.
    try:
        xx=D.Compute(D.Source(M.Operand.fixed(b'1')),D.Source(M.Operand.fixed(b'2')),P)
        yy=D.Compute(xx,D.Source(M.Operand.fixed(b'37')),Q)
        D.plan([yy])
    except D.Incompatible:reject=True
    else:reject=False
    assert reject
    return dict(cp=[P.wire_sha256,Q.wire_sha256],full=full.info,full_target=fd,full_count_visits=fcd,
        full_post_s=full_post_s,full_evidence_float=float(full.evidence),
        full_tied_expected_eos={key:float(sum(w for (s,u,a),w in L.items() if a==N.EOS)) for key,L in FC.items()},
        cut=cut.info,cut_target=vd,cut_count_visits=ccd,cut_evidence_float=float(cut.evidence),
        explicit_shared_assignments=len(xs),retained_prior_mass=str(ret),retained_prior_mass_float=float(ret),
        target_joint_all_match=True,tied_cell_all_match=True,direct_s=direct_s,
        wrong_independent_clone_evidence_float=float(wrong),shared_evidence_differs=True,
        incompatible_prepad_rejected=reject,wall_s=time.perf_counter()-start,
        scope='Actual frozen native channels, shared latent X sampled once, same-ref equal lengths allow Q15 prepad. No corpus, known arithmetic, quality or throughput claim. Explicit cutoff retains mass.')
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))
