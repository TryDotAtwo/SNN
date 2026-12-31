"""Actual frozen cyclic-epsilon backward and tree duality controls."""
from fractions import Fraction as F
import itertools,time,json,sys
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M
import pretrain_native_shared_latent_20261231 as S
import pretrain_native_tree_inside_outside_20261231 as T
MS=10000;MC=256

def run(w0,w1):
    start=time.perf_counter();P=N.Native.load(w0);Q=N.Native.load(w1)
    assert P.wire_sha256=='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
    assert Q.wire_sha256=='01c6e54531b8da08eb7973065ea27c53cce0fd2f3e9195f29e86aa228ac2e1d4'
    # One genuine weighted output potential, not an indicator.
    G,gd=S.compile_observation(P,b'8',1,b'1','whole',max_states=MS,max_scc=MC)
    sib=M.Operand.native(P,b'1',b'2')
    cut=M.Operand(sib.W.restriction(1),sib.reverse)
    ys=[b'']+[bytes([y]) for y in N.ABC[:-1]]
    py=[P.likelihood(b'1',b'2',y) for y in ys];m=sum(py)
    xs=[b'',b'0',b'12'];bwd=[]
    for slot in (0,1):
        t=time.perf_counter()
        full,d=T.backward(Q,sib,G,slot,max_states=MS,max_scc=MC)
        small,sd=T.backward(Q,cut,G,slot,max_states=MS,max_scc=MC)
        direct=[]
        for x in xs:
            z=F(0)
            for y,w in zip(ys,py):
                a,b=(x,y) if slot==0 else (y,x)
                pr=M.Operand.native(Q,a,b)
                j,_=S.posterior(pr,[G],max_states=MS,max_scc=MC)
                z+=w*j.evidence
            assert small.value(x)==z and z<=full.value(x)<=z+1-m
            direct.append(float(z))
        bwd.append(dict(slot=slot,full=d,cut=sd,direct_values=direct,full_values=[float(full.value(x)) for x in xs],
                         exact_direct_sibling_sums=len(xs),actual_sibling_strings=len(ys),wall_s=time.perf_counter()-t))
    # Full actual mixed native operation tree with intermediate observation
    # and root observation; inside and outside are independent evaluations.
    A=T.Leaf(M.Operand.native(P,b'1',b'2'))
    B=T.Leaf(M.Operand.native(Q,b'3',b'4'))
    H=T.Branch(A,B,Q,(T.event_potential(b'0','prefix'),))
    K=T.Leaf(M.Operand.fixed(b'7'))
    R=T.Branch(H,K,P,(T.event_potential(b'1','whole'),))
    t=time.perf_counter();tree=T.TreeInference(R,max_states=MS,max_scc=MC)
    inside_s=time.perf_counter()-t;post=[];t=time.perf_counter()
    for name,node in [('root',R),('inner',H),('leafA',A),('leafB',B),('fixed',K)]:
        J,d=tree.marginal(node)
        assert J.evidence==tree.evidence and J.evidence>0 and sum(J.conditional().W.alpha)==1
        info=tree.info[id(node)]
        post.append(dict(name=name,joint=d,summary=info,inside=tree.ins[id(node)].W.stats(),
                         outside=tree.out[id(node)].W.stats()))
    return dict(cp=[P.wire_sha256,Q.wire_sha256],weighted_output_factor=gd,
        sibling_cut_mass=str(m),sibling_cut_mass_float=float(m),backward=bwd,
        tree=dict(evidence=str(tree.evidence),evidence_float=float(tree.evidence),inside_s=inside_s,
            marginal_s=time.perf_counter()-t,nodes=post,all_exact_evidence_equal=True),
        wall_s=time.perf_counter()-start,
        scope='Actual frozen conditional likelihoods and finite tree inside/outside algebra, no data fitting, no arithmetic correctness, no throughput claim.')
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))
