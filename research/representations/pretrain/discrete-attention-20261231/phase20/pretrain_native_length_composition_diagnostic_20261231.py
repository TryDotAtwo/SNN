"""Binding compatibility control; frozen NFTR providers only.
No corpus access or arithmetic labels. Public args: the two checkpoint wires.
"""
import itertools,time,json,sys
from fractions import Fraction as F
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C

def run(w0,w1):
    start=time.perf_counter()
    P=N.Native.load(w0);Q=N.Native.load(w1)
    assert P.wire_sha256=='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
    assert Q.wire_sha256=='01c6e54531b8da08eb7973065ea27c53cce0fd2f3e9195f29e86aa228ac2e1d4'
    a,b,fixed=b'12',b'4',b'37'
    k=len(fixed)+1 # includes all short/long/empty boundary regimes
    vals=[bytes(y) for i in range(k+1) for y in itertools.product(N.ABC[:-1],repeat=i)]
    p=[P.likelihood(a,b,z) for z in vals]
    tm=sum(p)
    W=C.from_native(P,a,b);WR=W.reverse()
    for z,w in zip(vals,p):
        oriented=z[::-1] if P.orientation&4 else z
        assert W.whole(oriented)==WR.whole(oriented[::-1])==w
    S=[b'',b'0',b'12']
    results=[]
    for slot in (0,1):
        t=time.perf_counter()
        full,I,info=C.compose(P,a,b,Q,fixed,slot,max_states=10000,max_scc=256)
        cut,J,cinfo=C.compose(P,a,b,Q,fixed,slot,max_states=10000,max_scc=256,max_latent_length=k)
        assert full.mass==1 and cut.mass==tm
        for z,w in zip(vals,p):
            x,y=(z,fixed) if slot==0 else (fixed,z)
            assert J.whole(N.pair_views(x,y,Q.orientation))==w
            assert I.whole(N.pair_views(x,y,Q.orientation))==w
        db=time.perf_counter()-t
        exact=[F(0)]*len(S);prefix=[F(0)]*len(S)
        t=time.perf_counter()
        for z,w in zip(vals,p):
            x,y=(z,fixed) if slot==0 else (fixed,z)
            for j,r in enumerate(S):
                exact[j]+=w*Q.likelihood(x,y,r)
                prefix[j]+=w*Q.prefix(x,y,r)
        direct=time.perf_counter()-t
        t=time.perf_counter()
        for j,r in enumerate(S):
            assert exact[j]==cut.likelihood(r)
            assert prefix[j]==cut.prefix(r)
            assert exact[j]<=full.likelihood(r)<=exact[j]+1-tm
            assert prefix[j]<=full.prefix(r)<=prefix[j]+1-tm
        for r in (b'',b'0'):
            for V in (full,cut):
                assert V.prefix(r)==V.likelihood(r)+sum(V.prefix(r+bytes([y])) for y in N.ABC[:-1])
                assert V.atom_prefix(r)==V.atom_exact(r+bytes([Q.marker]))+sum(V.atom_prefix(r+bytes([y])) for y in N.ABC[:-1])
        checks=time.perf_counter()-t
        results.append(dict(slot=slot,unbounded=info,restricted=cinfo,
            visit=full.visit_diag,cut_visit=cut.visit_diag,
            max_full_visit_bits=max(max(v.numerator.bit_length(),v.denominator.bit_length()) for v in full.v),
            alignment_strings=len(vals),whole_exact_checks=len(S),prefix_exact_checks=len(S),
            mass_extension_checks=8,build_and_alignment_checks_s=db,enumeration_s=direct,final_checks_s=checks, 
            selected_prefix_probability=[float(full.prefix(r)) for r in S], 
            selected_whole_probability=[float(full.likelihood(r)) for r in S]))
    return dict(producer=P.wire_sha256,consumer=Q.wire_sha256,producer_orientation=P.orientation,consumer_orientation=Q.orientation,
        raw_args=[a.hex(),b.hex(),fixed.hex()],restricted_length=k,restricted_mass=str(tm),restricted_mass_float=float(tm),
        reversal_strings=len(vals),results=results,wall_s=time.perf_counter()-start,
        scope='Exact conditional composition and alignment, no fit, no quality or throughput test. Bounds charges omitted producer mass; explicit reference state/SCC caps are diagnostic, not physical hard memory caps.')
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))
