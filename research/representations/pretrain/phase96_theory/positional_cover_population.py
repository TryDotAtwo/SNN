"""Source-only learned uniform cover topology plus clone relation."""
from positional_cover_learning import *
from time import perf_counter
import json,resource
def run():
    start=perf_counter();A=(0,1);base=lambda h,y:F(1,2)if y in A else F(0);old0=Model(b'U2',1,(1,1))
    old=StateModel(old0,Library(2,(1,0),()),1,((1,0,2),))
    true=CoverModel(old,Cocycle(old.library,2,(1,0),()),1,0,((1,0,2),))
    cap=min_effective_cover(old);assert len(true.wire())==cap
    h=bytes((0,0,1,1));H=observer_prefix(true,h,base,A);p=observer_prefix(true,h+bytes((0,)),base,A)/H
    # Every old-state-only positive weight relation, regardless tickets,
    # has equal donor distributions in both parity states at this h.
    assert p==F(11,20)
    margin=2*H*(p-F(1,2))**2;mass=8*(cap-len(old.wire()))//margin+1
    docs=tuple(map(bytes,product(A,repeat=5)));W=tuple(mass*observer_prefix(true,w,base,A)for w in docs);assert sum(W)==mass
    L=Ledger(docs,old0,base,(),weights=W)
    s=perf_counter();M,S=fit(L,old,cap,tickets=(0,1,2),scales=(1,));elapsed=perf_counter()-s
    assert S['global_certificate']and isinstance(M,CoverModel)
    for w in docs:assert observer_prefix(M,w,base,A)==observer_prefix(true,w,base,A)
    return dict(source_docs=len(docs),population_mass=int(mass),witness=list(h),target_prob=str(p),every_old_state_prob='1/2',per_mass_KL_lower=str(margin),old_bytes=len(old.wire()),selected_bytes=len(M.wire()),r=M.r,default_cocycle=M.cocycle.default,operation_groups=repr(M.cocycle.groups),mode=M.mode,overrides=repr(M.changes),wire_hex=M.wire().hex(),solver=S,fit_seconds=elapsed,total_seconds=perf_counter()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(),indent=2))
