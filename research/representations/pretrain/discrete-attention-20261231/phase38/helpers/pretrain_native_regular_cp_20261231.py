"""One frozen learned native producer, CP-only format contract control.
No arithmetic target, training data or old evaluation bodies.
"""
from fractions import Fraction as F
from pathlib import Path
from random import Random
from time import perf_counter
import hashlib,json
import pretrain_native_regular_condition_20261231 as C
import pretrain_native_regular_sample_20261231 as S
from learned_native_fst import Native,ABC,AI,EOS

CP_SHA='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
def source(native,a,b):
    E,m,l=native._cycle(a,b);stop=tuple(p[AI[EOS]] for p in E)
    R=[]
    for i,p in enumerate(E):
        j=i+1 if i+1<len(E) else m
        R.append(tuple((bytes([y]),j,p[k]) for k,y in enumerate(ABC[:-1]) if p[k]))
    return C.Source((F(1),)+(F(0),)*(len(E)-1),stop,tuple(R)),dict(preperiod=m,period=l)
def mass(src,w):
    c=C.Cursor(src)
    for x in w:
        if not c.law().get(x,F(0)):return F(0)
        c.feed(x)
    return c.exact_stop_mass()
def fmt(x):
    if isinstance(x,F):return dict(numerator=x.numerator,denominator=x.denominator,approx=float(x))
    if isinstance(x,bytes):return x.hex()
    if isinstance(x,dict):return {k:fmt(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [fmt(v) for v in x]
    return x
def run(path):
    t=perf_counter();w=path.read_bytes()
    if len(w)!=226 or hashlib.sha256(w).hexdigest()!=CP_SHA:raise ValueError('frozen producer')
    N=Native.load(w);a,b=b'0',b'1';base,cycle=source(N,a,b);load=perf_counter()-t
    raw=C.decimals();D=raw.reverse() if N.orientation&4 else raw
    G0,prep=C.product(base,D);G,q=C.quotient(G0);t=perf_counter();B=S.Bounds(G,keep_layers=True);bounds_setup=perf_counter()-t
    # Structural work-limited bound refinement, compare exact solve cost
    # before any expensive probe; no arbitrary target precision.
    P=S.price_plan(G,B,need_exact_law=True);sweep=6*(sum(map(len,G.T))+G.n)
    horizon=P['direct_build_ops_upper']//sweep if sweep else 0
    for _ in range(horizon):B.step()
    bounds=B.expected_bounds();cert=B.tv_bound()
    plan_law=S.price_plan(G,B,need_exact_law=True)
    plan_no_solve=S.price_plan(G,B,max_solve_ops=0)
    # Actual exact potential and expected decisions for both exact backends.
    H=C.Direct(G);expected=H.expected()
    assert bounds['accept'][0]<=H.Z<=bounds['accept'][1]
    assert bounds['expected_attempts'][0]<=expected['expected_attempts']<=bounds['expected_attempts'][1]
    if bounds['rejection_decisions'][1] is not None:assert bounds['rejection_decisions'][0]<=expected['rejection_decisions']<=bounds['rejection_decisions'][1]
    L0=C.local_viability(G)
    if N.orientation&4:
        forward,rev=C.reverse_source(H.source);local,lrev=C.reverse_source(L0)
    else:forward=H.source;local=L0;rev=lrev=None
    probes=(b'',b'0',b'0.',b'.1',b'0.1',b'0..1',b'00')
    z=[]
    for u in probes:
        p=N.likelihood(a,b,u);x=mass(forward,u);v=mass(local,u)
        assert x==(p/H.Z if raw.match(u) else 0)
        z.append(dict(format_class='valid' if raw.match(u) else 'invalid',length=len(u),unconditioned=p,conditional=x,local_mask=v,
                      difference=x-v))
    states=[]
    for i,row in enumerate(G.rows):
        v=([F(1)] if G.stop[i] else [])+[H.h[j] for w,j,p in row]
        if len(set(v))>1:states.append(i)
    # Sample exact accepted outputs, do not print arithmetic-looking answer.
    # Deterministic seed only for implementation path reproducibility.
    rng=Random(71912);x=S.raw_draw(H.source,rng);assert x['status']=='accepted'
    y=S.rejection(G,rng);assert y['status']=='accepted'
    B0=S.Bounds(G);sam=S.Lazy(G,B0);r0=sam.run(rng,max_sweeps=0,exact_fallback=False)
    r1=sam.run(rng,max_sweeps=0,exact_fallback=True)
    assert r1['status']=='accepted'
    def accepted(w):return raw.match(w[::-1] if N.orientation&4 else w)
    assert accepted(x['word']) and accepted(y['word']) and accepted(r1['word'])
    b0=S.uncompiled_rejection(base,D,rng,max_attempts=1)
    if b0['status']=='accepted':assert accepted(b0['word'])
    # Expose bounded truncated approximation only as a certified option,
    # not used to substitute exact samples. User tolerance not assumed.
    def strip(v):return {k:x for k,x in v.items() if k!='word'}
    return fmt(dict(CP_bytes=len(w),CP_sha=CP_SHA,orientation=N.orientation,original_states=len(N.cells),cycle=cycle,
                declared_contract='ASCII decimal lexical format only, unrestricted length',fixed_input_policy='lexicographic distinct one-byte digits',
                source=base.stats(),dfa_states=len(raw.table),emission_order_dfa_states=len(D.table),product=prep,quotient=q,
                direct=H.report(),expected=expected,reverse_forward_factors=rev,local_reverse_factors=lrev,
                local_unequal_potential_states=len(states),format_probes=z,
                bounds=fmt(bounds),bounds_resources=B.stats(),bounded_truncation_tv_upper=cert,
                structural_sweep_budget=horizon,bounds_setup_seconds=bounds_setup,
                exact_law_plan=plan_law,no_numeric_solve_plan=plan_no_solve,
                direct_sample=strip(x),rejection_sample=strip(y),lazy_initial=strip(r0),lazy_resumed=strip(r1),uncompiled_attempt=strip(b0),
                no_output_semantics=True,load_seconds=load,total_seconds=perf_counter()-t))
if __name__=='__main__':print(json.dumps(run(Path('learned_native_fst.bin'))))
