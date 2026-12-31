"""Exact source-only recurrent position-state population mechanism.
No supplied latent states, arithmetic/position operator or kernel row."""
from positional_state_learning import *
from time import perf_counter
import json,resource
def run():
    start=perf_counter();A=(0,1);base=lambda h,y:F(1,2)if y in A else F(0);old=Model(b'U2',1,(1,1))
    # Construct arbitrary proper source via one reversible byte-independent
    # transition (the learner never gets state labels or operation names).
    true=StateModel(old,Library(2,(1,0),()),1,((1,0,2),))
    cap=effective_min_fee(old);assert len(true.wire())==cap
    h=bytes((0,1,0));H=observer_prefix(true,h,base,A)
    p=observer_prefix(true,h+bytes((1,)),base,A)/H;q=observer_prefix(old,h+bytes((1,)),base,A)/observer_prefix(old,h,base,A)
    assert p==F(9,28)and q==F(5,12)
    margin=2*H*(p-q)**2;mass=8*(cap-len(old.wire()))//margin+1
    docs=tuple(map(bytes,product(A,repeat=4)));W=tuple(mass*observer_prefix(true,w,base,A)for w in docs);assert sum(W)==mass
    L=Ledger(docs,old,base,(),weights=W)
    # All deterministically feasible first-use state traces, no supplied
    # operation bank, arbitrary finite offered pair tickets (0,1,2), both
    # reversible/general completions. No max state bound supplied.
    t=perf_counter();M,S=fit(L,cap,tickets=(0,1,2),scales=(1,));elapsed=perf_counter()-t
    assert S['global_population_certificate']and isinstance(M,StateModel)
    assert len(M.wire())==cap
    for w in docs:assert observer_prefix(M,w,base,A)==observer_prefix(true,w,base,A)
    for n in range(1,5):assert sum(observer_prefix(M,bytes(w),base,A)for w in product(A,repeat=n))==1
    return dict(docs=len(docs),population_mass=int(mass),witness_h=list(h),witness_q_target=str(p),witness_q_old=str(q),per_mass_KL_lower=str(margin),old_bytes=len(old.wire()),selected_bytes=len(M.wire()),wire_hex=M.wire().hex(),states=M.n,default_op=M.library.default,operation_groups=repr(M.library.groups),reversible=M.library.reversible,matrix_overrides=repr(M.changes),solver=S,fit_seconds=elapsed,total_seconds=perf_counter()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(),indent=2))
