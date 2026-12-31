"""Exact shared-variable controls on frozen NFTR wires, no data fit."""
from dataclasses import replace
from fractions import Fraction as F
import itertools,time,json,sys
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M
import pretrain_native_shared_latent_20261231 as S

def direct(Q,fixed,slot,r,kind,z):
    a,b=(z,fixed) if slot==0 else (fixed,z)
    return Q.prefix(a,b,r) if kind=='prefix' else Q.likelihood(a,b,r)

def run(w0,w1):
    start=time.perf_counter();P=N.Native.load(w0);Q=N.Native.load(w1)
    assert P.wire_sha256=='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
    assert Q.wire_sha256=='01c6e54531b8da08eb7973065ea27c53cce0fd2f3e9195f29e86aa228ac2e1d4'
    a,b=b'12',b'4';k=2
    zs=[bytes(y) for i in range(k+1) for y in itertools.product(N.ABC[:-1],repeat=i)]
    probs=[P.likelihood(a,b,z) for z in zs];pm=sum(probs)
    # First two are actual unchanged providers; latter two are purely
    # structural ABI controls exercising opposite read/output orientation.
    specs=[(Q,b'37',0,b'0','prefix'),
           (P,b'8',1,b'1','whole'),
           (replace(Q,orientation=Q.orientation^(1|4)),b'37',0,b'0','prefix'),
           (replace(P,orientation=P.orientation^(2|4)),b'',1,b'','whole')]
    pot=[];rows=[];finfo=[]
    for p,fixed,slot,r,kind in specs:
        f,info=S.compile_observation(p,fixed,slot,r,kind,max_states=10000,max_scc=256)
        vals=[direct(p,fixed,slot,r,kind,z) for z in zs]
        assert all(f.value(z)==v for z,v in zip(zs,vals))
        pot.append(f);rows.append(vals);finfo.append(dict(
            orientation=p.orientation,slot=slot,fixed=fixed.hex(),event=r.hex(),kind=kind,
            reversed_latent_read=f.reverse,direct_checks=len(zs),diag=info))
    prior=M.Operand.native(P,a,b);cut=M.Operand(prior.W.restriction(k),prior.reverse)
    out=[]
    for ids in ((0,1),(0,2)):
        t=time.perf_counter();fs=[pot[i] for i in ids]
        full,info=S.posterior(prior,fs,max_states=10000,max_scc=256)
        small,ci=S.posterior(cut,fs,max_states=10000,max_scc=256)
        expect=[p*rows[ids[0]][j]*rows[ids[1]][j] for j,p in enumerate(probs)]
        e=sum(expect)
        assert small.evidence==e
        assert e<=full.evidence<=e+1-pm
        assert all(full.joint_value(z)==small.joint_value(z)==v for z,v in zip(zs,expect))
        conditional=full.conditional()
        assert sum(conditional.W.alpha)==1
        for z,v in zip(zs,expect):
            assert conditional.W.whole(z[::-1] if conditional.reverse else z)*full.evidence==v
        out.append(dict(factor_ids=ids,full=info,cut=ci,full_evidence_float=float(full.evidence),
                        direct_evidence_float=float(e),joint_checks=len(zs),conditional_checks=len(zs),
                        wall_s=time.perf_counter()-t))
        if ids==(0,1):
            q0,_=S.posterior(prior,[fs[0]],max_states=10000,max_scc=256)
            q1,_=S.posterior(prior,[fs[1]],max_states=10000,max_scc=256)
            wrong=q0.evidence*q1.evidence
            out[-1]['independent_alias_wrong_evidence_float']=float(wrong)
            out[-1]['shared_differs_from_independent']=full.evidence!=wrong
    return dict(cp=[P.wire_sha256,Q.wire_sha256],prior_args=[a.hex(),b.hex()],latent_truncation=k,
        prior_retained_mass=str(pm),prior_retained_mass_float=float(pm),factors=finfo,posterior_cases=out,
        wall_s=time.perf_counter()-start,
        scope='Exact fixed-other-operand output observation pullback and same latent draw posterior; no corpus or arithmetic accuracy. Cases0,1 use unchanged frozen consumers; cases2,3 artificial ABI orientation controls only.')
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))
