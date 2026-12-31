"""Exact constructed population mechanism control, NOT empirical natural data.
All 4-symbol words of minimal real-context similarity horizon. All positive
one-byte integer tickets and every executable predicate offered within
minimal nontrivial tree fee. Corpus mass derived from analytical KL margin,
not fitted or repeated trials."""
from donor_key_structure import *
from donor_key_learning import *
from itertools import product
from time import perf_counter
import json,resource

def run():
    start=perf_counter();A=tuple(range(4));B=lambda h,y:F(1,4)if y in A else F(0)
    old=Model(b'U4',1,(1,1))
    # Generic one-bit latent key law, not supplied to learner.
    true=old.add(3,(Predicate(2,1,0),0,1))
    fee0=len(true.wire())-len(old.wire())
    assert fee0==7
    # Raw query h=(0,1,2) has no prior equal literal suffix for any d>=1;
    # nonzero key similarity with a different previous real byte gives
    # target q(1|h)=25/72, uniform donor q=7/24. d=0 also uniform.
    h=bytes((0,1,2));y=1
    H=observer_prefix(true,h,B,A)
    p=observer_prefix(true,h+bytes((y,)),B,A)/H
    q=F(7,24)
    assert p==F(25,72) and p-q==F(1,18)
    # Pinsker on this single conditional: KL bits >=2 TV² >=2 delta².
    # The mass threshold even beats all suffix-depth/ticket comparators
    # if their added representation is free, as well as OFF.
    margin=2*H*(p-q)**2
    total=8*fee0//margin+1
    # Fractional weights = exact population objective times mass; no sampled
    # data or statistical quality estimate. All 4^4 strings, no labels.
    docs=tuple(map(bytes,product(A,repeat=len(h)+1)))
    weights=tuple(total*observer_prefix(true,w,B,A)for w in docs)
    assert sum(weights)==total
    L=Ledger(docs,old,B,weights=weights)
    built=perf_counter()
    # One-byte ticket + minimal nontrivial executable tree. Larger physical
    # programs cannot have greater paid score than exact population oracle
    # once a minimal-cost oracle-saturating model is reached.
    cap=len(old.wire())+fee0
    # Choose first positive integer ticket without oracle knowledge; exact
    # all-use auxiliary finds a structural seed, never accepted by proxy.
    X,Q=best_auxiliary(L,1,cap)
    seeded=perf_counter()
    Y,S=fit_joint(L,cap,incumbent=X)
    end=perf_counter()
    assert S['complete'] and Y!=old
    raw=L.raw(L.labels(Y.heads[-1][1]),Y.heads[-1][0])
    assert cmp(raw,L.oracle())==0 and len(Y.wire())==len(true.wire())
    # Independent whole proper prefix law, all support, exact equality.
    for w in docs:assert observer_prefix(true,w,B,A)==observer_prefix(Y,w,B,A)
    # Entire larger-code family excluded by saturated population empirical
    # oracle and minimum structural fee. No-head / constant-head same law.
    delta=bag_add(raw,minus(L.oldraw));p0=fee(delta,fee0)
    return dict(docs=len(docs),population_mass=int(total),witness_history=list(h),witness_symbol=y,witness_prefix_mass=str(H),target_probability=str(p),all_suffix_probability=str(q),per_mass_KL_lower=str(margin),suffix_paid_advantage_lower=str(total*margin-8*fee0),old_bytes=len(old.wire()),selected_bytes=len(Y.wire()),ticket=Y.heads[-1][0],tree=repr(Y.heads[-1][1]),wire_hex=Y.wire().hex(),raw_gain_bits=tuple(map(str,enclosure(delta,32))),paid_gain_bits=tuple(map(str,enclosure(p0,32))),menu=len(L.menu),profiles=len(L.profiles),auxiliary=Q,exact=S,prepare_seconds=built-start,auxiliary_seconds=seeded-built,search_seconds=end-seeded,total_seconds=perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(),indent=2))
