"""One source-only known seven-capture provider. Exact physical-code
prior, delayed fresh slab at public prefix, partial replay-zero support.
Independent explicit finite reference only for acceptance; not runtime."""
from fractions import Fraction as F
from math import prod
from itertools import product
from time import perf_counter
from collections import Counter
import json
from latent_symbolic_decision import Arena
from latent_capture_factor import Work,STOP,uv,Refused
from lazy_projective_score import Filter
from lazy_projective_control import OPTIONS,N,pri,provider
from edge_interface_kernel import qrow
from global_row_code import Book,read,MODES
from prequential_code_mass import total
from prequential_birth import Reader,restore
ALPH=tuple(sorted(set(b'stbcarxypq')))+(STOP,)
BASE={y:F(1,len(ALPH))for y in ALPH}
def base(h):return BASE
def factory(B,D,h):
    A=Arena(B.domains);W=Work();R=Filter(A,0,pri(A,W),provider,strip=True,projective=True,work=W)
    for y in h:R.observe(y)
    return R
def native(d,t):
    R=tuple(OPTIONS[g][j]for g,j in enumerate(d))
    def pair(a,b):
        return F(1,2)*sum(R[a][1+2*z+x]*R[b][1+2*z+x]for z,x in product((0,1),repeat=2))
    if t==0:L=(('s',R[0][5]),('t',1-R[0][5]))
    elif t<=2*N:
        if t%2:
            p=R[(t-1)//2][0];L=(('b',p),('c',1-p))
        else:L=(('a',F(1)),)
    elif t==2*N+1:L=(('r',F(1)),)
    elif t==2*N+2:L=(('x',F(1)),)
    elif t==2*N+3:
        p=(pair(0,1)+pair(0,N-1))/2;L=(('x',p),('y',1-p))
    elif t==2*N+4:L=(('p',R[1][5]),('q',1-R[1][5]))
    else:return {y:F(y==STOP)for y in ALPH}
    D={ord(y):p for y,p in L};return {y:D.get(y,F(0))for y in ALPH}
def ticket(B,d,mode=None):return F(1,1<<(8*len(B.wire(d,mode))))
def run():
    t0=perf_counter();B=Book(b'LPC1'+uv(N),tuple(tuple(qrow(r)for r in V)for V in OPTIONS));D=tuple(tuple(range(2))for _ in OPTIONS);O=tuple((0,)if i==1 else v for i,v in enumerate(D));U=tuple((1,)if i==1 else v for i,v in enumerate(D));raw=b's'+b'ba'*N+b'rxxp'
    R=Reader(ALPH,base,factory,max_active=2);checks=0;lawchecks=0;peak=0;workall=[];logs=[]
    A=Arena(B.domains);M,MR=total(A,(),B,D);X,XR=total(A,(),B,D,'descriptions') # verify actual tagged prior sums distinct codewords
    # Independent explicit finite reference (128 actual code maps).
    W={d:ticket(B,d)for d in product(*D)}
    desc=sum((ticket(B,d,m)for d in W for m in MODES),F(0))
    assert M==sum(W.values(),F(0)) and X==desc and X>M and X<=3*M;checks+=1
    T=R.birth(B,O);assert T['certified'] and T['added']==sum((W[d]for d in product(*O)),F(0));checks+=1
    # Independent absolute path masses. Unborn and invalid descriptions
    # all use base. Retired/warm-zero code mass is permanent base.
    C={(0,d):W[d]for d in product(*O)};dorm=1-T['ticket'];dead=F(0);prior=1-T['ticket'];spawn=None;restore_meta=None;prune=None
    def nextlaw(t):
        P={y:(dorm+dead)*BASE[y]for y in ALPH}
        for (i,d),w in C.items():
            Q=native(d,t)
            for y,p in Q.items():P[y]+=w*p
        z=dorm+dead+sum(C.values(),F(0));return z,{y:p/z for y,p in P.items()}
    for t,y in enumerate(tuple(raw)+(STOP,)):
        if t==1:
            before=R.prefix;spawn=R.birth(B,U)
            V=tuple(product(*U));ticket0=sum((W[d]for d in V),F(0));alive=sum((W[d]for d in V if native(d,0)[ord('s')]),F(0));z0=dorm/prior
            assert spawn['certified'] and spawn['ticket']==ticket0 and spawn['warm_alive']==alive and 0<alive<ticket0 and R.prefix==before;checks+=1
            assert spawn['added']*before==z0*alive and spawn['warm_dead_to_base']*before==z0*(ticket0-alive);checks+=1
            for d in V:
                if native(d,0)[ord('s')]:C[1,d]=z0*W[d]
            dead+=z0*(ticket0-alive);dorm-=z0*ticket0;prior-=ticket0
            # A past-prefix-credit bug would multiply each new live
            # code by native P(s)=2/3, not the actual base 1/11.
            assert sum((C[1,d]for d in V if (1,d)in C),F(0))==BASE[ord('s')]*alive!=sum((W[d]*native(d,0)[ord('s')]for d in V),F(0));checks+=1
            old=R.wire()
            try:R.birth(B,O);raise RuntimeError("duplicate physical code allowed")
            except ValueError:pass
            assert R.wire()==old;checks+=1
            B2=Book(b'OTHER-PROGRAM',B.choices);assert not R.birth(B2,O)['certified'] and R.wire()==old;checks+=1
        if t==len(raw):
            # Exact posterior mass retirement before STOP. This CHANGES
            # the future law; reference transports precisely this mass.
            z=dorm+dead+sum(C.values(),F(0));m=sum((w for (i,d),w in C.items()if i==1),F(0));old=R.wire();assert not R.retire((1,),F(0))['certified']and R.wire()==old;checks+=1
            prune=R.retire((1,),m/z);assert prune['certified'] and prune['mass']==m/z and R.prefix==z;checks+=1
            dead+=m;C={k:w for k,w in C.items()if k[0]!=1}
        z,P=nextlaw(t);Q0=R.prepare();assert P==Q0 and z==R.prefix and sum(Q0.values(),F(0))==1;lawchecks+=len(P)
        if t==1:
            # Exact retained entropy / replay ABI. Choose a dyadic cell
            # wholly inside the actual observed b CDF interval, not a
            # claim of random sample quality. No entropy spent before cap.
            a=sum((p for x,p in P.items()if x<y),F(0));b=a+P[y];k=0
            while True:
                L=(a.numerator*(1<<k)+a.denominator-1)//a.denominator
                if F(L+1,1<<k)<=b:break
                k+=1
            assert R.sample(lambda:0,0)is None;checks+=1
            snap=R.wire();ts=perf_counter();R0=restore(snap,ALPH,base,factory,max_active=2);assert R0.wire()==snap and R0.prefix==R.prefix and R0.prepare()==P;checks+=1
            E=iter((L>>j)&1 for j in range(k-1,-1,-1));assert R0.sample(lambda:next(E),k)==y;checks+=1
            restore_meta=dict(wire_bytes=len(snap),seconds=perf_counter()-ts,entropy_bits=k);R=R0
        p=R.commit(y);assert p==P[y];checks+=1
        dorm*=BASE[y];dead*=BASE[y];C={k:w*native(k[1],t)[y]for k,w in C.items()if w*native(k[1],t)[y]}
        peak=max(peak,R.state_payload());z0=dorm+dead+sum(C.values(),F(0));assert z0==R.prefix and R.reserve==prior;checks+=1
        logs.append(dict(t=t,selected=y,raw_probability=p,posterior_live=len(R.active)))
    assert R.done and R.prefix>0 and R.baseonly==(dead/R.prefix);checks+=1
    # Report actual receipts and work, no raw text exposed.
    def small(r):
        return {k:v for k,v in r.items()if k not in ('initial_report','retired')}
    print(json.dumps(dict(scope="source-only prior latent provider/actual row code, exact adaptive cold/warm birth; no natural raw",checks=checks,full_law_entries_checked=lawchecks,alphabet_size=len(ALPH),selected_events=len(logs),cold_birth=small(T),
      warm_birth=small(spawn),retirement=small(prune),actual_Kraft_canonical=M,actual_Kraft_descriptions=X,prior_modes_differ=True,prior_mass_work=dict(canonical={k:v for k,v in MR.items()if k!='masses'},description={k:v for k,v in XR.items()if k!='masses'}),
      final_prefix=R.prefix,final_posterior_dormant=R.dormant,final_permanent_base=R.baseonly,final_active=tuple((i,p)for i,(p,S)in R.active.items()),
      replay=restore_meta,peak_named_state_payload=peak,final_replay_wire_bytes=len(R.wire()),active_reports=tuple((i,S.report())for i,(p,S)in R.active.items()),retired_reports=tuple(prune['retired']),direct_reference_models=len(W),seconds=perf_counter()-t0),default=str))
if __name__=='__main__':run()
