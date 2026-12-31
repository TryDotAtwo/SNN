"""Finite exact direct controls for independent weighted compiler.
No corpus, conditional fit, or arithmetic correctness test.
"""
from dataclasses import replace
from fractions import Fraction as F
import itertools,time,json,sys
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M

def path_mixture(rows,reverse=False):
    # Deliberately separate paths, incl duplicate strings, to test latent
    # multiplicity preservation rather than unique-string assumption.
    a=[];e=[];f=[]
    for w,z in rows:
        z=z[::-1] if reverse else z;k=len(a)
        a.extend([w]+[F(0)]*len(z))
        e.extend([((y,k+i+1,F(1)),) for i,y in enumerate(z)]+[()])
        f.extend([F(0)]*len(z)+[F(1)])
    return M.Operand(C.WA(tuple(a),tuple(e),tuple(f)),reverse)

def grouped(rows):
    z={}
    for a,b in rows:z[b]=z.get(b,F(0))+a
    return list((a,b) for b,a in z.items())

def direct(A,B,Q,S):
    p=[F(0)]*len(S);w=[F(0)]*len(S)
    for a,x in A:
        for b,y in B:
            m=a*b
            for i,r in enumerate(S):
                p[i]+=m*Q.prefix(x,y,r);w[i]+=m*Q.likelihood(x,y,r)
    return p,w

def check_align(I,A,B,Q):
    for a,x in A:
        for b,y in B:assert I.whole(N.pair_views(x,y,Q.orientation))==a*b

def check_law(V,S,p,w,bound=F(0)):
    for r,a,b in zip(S,p,w):
        assert a<=V.prefix(r)<=a+bound
        assert b<=V.likelihood(r)<=b+bound
    for r in (b'',b'0'):
        assert V.prefix(r)==V.likelihood(r)+sum(V.prefix(r+bytes([y])) for y in N.ABC[:-1])
        assert V.atom_prefix(r)==V.atom_exact(r+bytes([V.marker]))+sum(V.atom_prefix(r+bytes([y])) for y in N.ABC[:-1])

def native_values(P,a,b,k):
    return [(P.likelihood(a,b,z),z)
            for i in range(k+1) for y in itertools.product(N.ABC[:-1],repeat=i) for z in [bytes(y)]]

def run(w0,w1):
    start=time.perf_counter();P=N.Native.load(w0);Q=N.Native.load(w1)
    assert P.wire_sha256=='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
    assert Q.wire_sha256=='01c6e54531b8da08eb7973065ea27c53cce0fd2f3e9195f29e86aa228ac2e1d4'
    sa=[(F(1,7),b''),(F(2,7),b'1'),(F(1,7),b'1'),(F(3,7),b'23')]
    sb=[(F(1,11),b''),(F(2,11),b'0'),(F(3,11),b'56'),(F(5,11),b'789')]
    A=path_mixture(sa,False);B=path_mixture(sb,True);ga=grouped(sa);gb=grouped(sb)
    S=[b'',b'0',b'12'];t=time.perf_counter();mx=0
    for o in range(32):
        q=replace(Q,orientation=o) # ABI control, NOT learned checkpoints or quality
        V,I,info=M.compose_pair(A,B,q,max_states=10000,max_scc=256)
        assert V.mass==1
        check_align(I,ga,gb,q);p,w=direct(ga,gb,q,S);check_law(V,S,p,w)
        mx=max(mx,V.W.n)
    finite_s=time.perf_counter()-t
    # Actual independently acquired unlimited channels in both operand slots.
    x0=(b'1',b'2');x1=(b'3',b'4')
    A=M.Operand.native(P,*x0);B=M.Operand.native(Q,*x1)
    t=time.perf_counter();V,I,info=M.compose_pair(A,B,Q,max_states=10000,max_scc=256)
    W,J,cut=M.compose_pair(A,B,Q,max_states=10000,max_scc=256,limits=(2,1))
    build_s=time.perf_counter()-t
    ga=native_values(P,*x0,2);gb=native_values(Q,*x1,1)
    m=sum(a for a,z in ga)*sum(a for a,z in gb)
    assert V.mass==1 and W.mass==m
    t=time.perf_counter();check_align(I,ga,gb,Q);check_align(J,ga,gb,Q)
    align_s=time.perf_counter()-t
    t=time.perf_counter();p,w=direct(ga,gb,Q,S)
    direct_s=time.perf_counter()-t
    t=time.perf_counter();check_law(W,S,p,w);check_law(V,S,p,w,1-m)
    verify_s=time.perf_counter()-t
    # One genuine recursive child from the full composition, used as a new
    # independent leaf against a fixed raw operand in the first provider.
    t=time.perf_counter()
    R,K,ri=M.compose_pair(M.Operand.compiled(V),M.Operand.fixed(b'7'),P,
                           max_states=10000,max_scc=256)
    assert R.mass==1;assert R.prefix(b'')==1
    assert R.prefix(b'0')==R.likelihood(b'0')+sum(R.prefix(b'0'+bytes([y])) for y in N.ABC[:-1])
    recursive_s=time.perf_counter()-t
    return dict(frozen_sha=[P.wire_sha256,Q.wire_sha256],finite_control=dict(
        orientations=32,unique_pairs_each=len(grouped(sa))*len(grouped(sb)),duplicate_latent_path=True,
        exact_whole_prefix_events_each=2*len(S),max_output_states=mx,wall_s=finite_s),
        actual=dict(operand_raw_args=[[a.hex() for a in x0],[a.hex() for a in x1]],
            full=info,restricted=cut,restriction=[2,1],explicit_pairs=len(ga)*len(gb),
            retained_mass=str(m),retained_mass_float=float(m),build_s=build_s,alignment_checks_s=align_s,
            direct_s=direct_s,verification_s=verify_s,whole_prefix_checks=2*len(S),
            full_visit=V.visit_diag,cut_visit=W.visit_diag,max_visit_bits=max(max(v.numerator.bit_length(),v.denominator.bit_length()) for v in V.v),
            recursive=ri,recursive_s=recursive_s,recursive_visit=R.visit_diag),
        total_wall_s=time.perf_counter()-start,scope='Two independent latent draws, no shared alias; conditional composition exact and proper, not quality or production throughput. Artificial full orientation test only structural control, actual CP unchanged in actual section.')
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))
