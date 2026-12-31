from pretrain_architecture_fork_episodes_codec_20261231 import ForkLM
"""Two-component hidden-program binding audit, exact rational TRAIN evidence and brackets."""
from fractions import Fraction as Fr
from math import prod,log
def learned_bits(model,wire,raw,page=4096):
    d=ForkLM(model,wire);keys=sorted(k for k,(mode,s,t) in d.rows.items() if mode==2)
    if len(keys)!=2:raise ValueError('requires exactly two actual shared latent components')
    pri=[Fr(d.rows[k][2],255) for k in keys];post=[]
    for k in range(0,len(raw),page):
        d.reset()
        for x in raw[k:k+page]:d.observe(x)
        row=[]
        for j,g in enumerate(keys):
            t=d.rows[g][2];a,b=d.memory.get(g,(255-t,t));row.append(Fr(b,a+b))
        post.append(row)
    return pri,post
def solve(pr,post,digits=6):
    a,b=pr;lo=-min(a*b,(1-a)*(1-b));hi=min(a*(1-b),b*(1-a))
    v=[((x-a)/(a*(1-a)))*((y-b)/(b*(1-b))) for x,y in post]
    def mass(c):return prod((1+c*u for u in v),start=Fr(1))
    def grad(c):return sum((u/(1+c*u) for u in v),start=Fr(0))
    def qpair(c):return [c.numerator,c.denominator]
    # Strict positivity of raw fixed-state likelihoods keeps every marginal mixture >0 at endpoints.
    assert all(1+lo*u>0 and 1+hi*u>0 for u in v)
    l,h=lo,hi;iterations=0
    if grad(l)<=0:h=l
    elif grad(h)>=0:l=h
    while True:
        mid=(l+h)/2
        lb=mass(mid)
        ub=prod((max(1+l*u,1+h*u) for u in v),start=Fr(1))
        # Exact relative evidence bracket; digits is requested reporting precision, not an optimization hyperparameter.
        if ub<=lb*(1+Fr(1,10**digits)):break
        if grad(mid)>=0:l=mid
        else:h=mid
        iterations+=1
    return dict(pages=len(post),active_both=sum(bool(q) for q in v),priors=[qpair(x) for x in pr],
        feasible_covariance=[qpair(lo),qpair(hi)],opt_cov_interval=[qpair(l),qpair(h)],
        gain_lower_nats=log(float(lb)),gain_upper_nats=log(float(ub)),iterations=iterations,
        gain_ge_one_bit_cert=bool(lb>=2),gain_lt_one_bit_cert=bool(ub<2),
        source_blind_nats_upper=len(post)*log(1/max(min(a,1-a),min(b,1-b))),
        evidence_dependent_tangent_upper_nats=float(max(lo*grad(0),hi*grad(0))))
