"""Executable score and online-law checks for frozen RFE1 files; raw provisional calibration only."""
import math,numpy as np
from pretrain_architecture_fork_episodes_20261231 import pack,score,best_rate,logmix
from pretrain_architecture_fork_episodes_codec_20261231 import ForkLM
def replay(model,cp,raw,page):
    g=ForkLM(model,cp);nll=0.;maxmass=0;nhidden=0;both=0;calls=0
    for t,x in enumerate(raw):
        if t%page==0:g.reset()
        a,b=g.raw(x);nll+=math.log(b)-math.log(a);both+=g.a!=g.b;g.observe(x)
        bits=sum(a.bit_length()+b.bit_length() for a,b in g.memory.values())
        maxmass=max(maxmass,bits);nhidden=max(nhidden,len(g.memory));calls+=1
    return dict(nll=nll,prefixes=calls,active_two_distinct_states=both,peak_stored_posterior_payload_bits=maxmass,peak_persisted_groups=nhidden)
def controls():
    class M:pass
    M.f=[(0,0) if x==0 else (0,1) if x%2==0 else (1,0) for x in range(256)]
    M.e=[[0]*256 for _ in range(2)];M.e[0][0]=127;M.e[0][1]=128;M.e[1][0]=31;M.e[1][1]=224
    raw=bytes((0,1,1,0,1,0,0,0,1,0,1,1,1,0,1))*2;cases=0;maxdiff=0
    for mode in [0,1,2]:
        for t in ([255] if mode==0 else [1,51,127,254]):
            rows={0:(mode,1,t)};cp=pack(rows,0);g=ForkLM(M,cp)
            for x in raw:
                assert sum(g.dist())==1;g.observe(x)
            q=score(M.f,M.e,raw,cp,page=7)['nats'];q2=replay(M,cp,raw,7)['nll']
            assert abs(q-q2)<1e-11;maxdiff=max(maxdiff,abs(q-q2));cases+=1
    qs=[np.linspace(-1,2,31),np.array([-800.,0,801.]),np.zeros(5),np.arange(10)-11,np.linspace(.2,7,31)]
    for q in qs:
        t,a=best_rate(q);assert abs(max(logmix(q,z).sum() for z in range(256))-a)<1e-10
    return dict(whole_stream_cases=cases,normalized_full_vectors=cases*len(raw),worst_log_discrepancy=maxdiff,grid_rate_cases=len(qs))
