"""Joint all-use positive compatibility term weights and answer channels.

Fixed actual outer gate a. Let u_jb=t_j*head_weight_jb, sum u=1.
For actual per-term weighted support n_ij and target hits h_ij,
complete target ratio is (A_i·u)/(D_i·u), positive affine forms on
nonnegative simplex. NOT globally concave. At reference u0, concave
minorizer log numerator minus denominator tangent gives a valid MM
proposal; one Frank-Wolfe line updates ALL tied weights/head channels.
Numerical midpoint only proposes; actual rational tickets and exact
all-source score/full code/replay authority. A finite term bank has
separate rigorous all-rate perfect-head upper via Chart.upper.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import ceil,isfinite
from time import perf_counter
from collections import Counter
from latent_rule_provenance import Arena
from context_compatibility import Bank,Term,Model
from context_compatibility_fit import compile_axes
from raw_typed_answer import AnswerRow
from joint_key_head import REFUSALS
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


@dataclass(frozen=True)
class Result:
    banks:tuple
    upper:int
    stats:dict
    reason:object


def joint_mm(C,bank,rate,*,fee_floor=0,required=0,seconds=None):
    """One complete actual offered term library, arbitrary arity and
    answer alphabet. Uses N×J count arrays, NOT dense N×J×K matrix.
    Exact source upper independent of numeric optimization success.
    Rounding scale from actual smallest positive term mass gives
    <one-byte log regret versus numeric point; smaller physical
    ULEB ticket plateau proposals repriced exactly later.
    """
    a=F(rate);P=C.P;J=len(bank.terms);K=len(C.answers);N=C.N;W=P.W;L=P.L
    if not J or not 0<a<1 or seconds is not None and (not isfinite(seconds)or seconds<=0):raise ValueError('actual nonempty proper term library/rate')
    U=C.upper(bank,fee_floor=fee_floor,required=required,seconds=seconds).paid_upper
    if U<=required:return Result((),U,dict(route='certified complete term family upper'),None)
    A=Arena(L);reason=None;stats=Counter();best=None;end=W.end if seconds is None else min(W.end,perf_counter()+seconds)
    try:
        import numpy as np
        V=tuple(C.get(t.axes)for t in bank.terms);I=tuple(i for i in range(len(P.frames))if any(T[i][0]for T in V));m=len(I)
        if not m:return Result((bank,),U,dict(route='all actual terms empty'),None)
        A.add(7*m*J+9*m+7*J*(K+1));B=np.empty((m,J));H=np.empty((m,J));e=np.empty(m);v=np.empty(m);y=np.empty(m,dtype=np.int64);count=np.empty(m)
        alpha=float(a)
        for z,i in enumerate(I):
            f=P.frames[i];s=max(T[i][0]for T in V);p=sum(f.current,F(0))/2;q=sum(C.By[i],F(0))/2
            W.charge(J+1,kind='actual normalized compatibility numeric proposal geometry')
            B[z,:]=[float(F(T[i][0],s))for T in V];H[z,:]=[float(F(T[i][1],s))for T in V];e[z]=float(1/p);v[z]=float(1/(p*q));y[z]=C.Y[i];count[z]=f.count
        if not all(np.isfinite(x).all()for x in(B,H,e,v,count))or np.any(count<=0):raise Refused('actual numeric finite range')
        total=sum(t.ticket for t in bank.terms);u=np.zeros((J,K+1))
        for j,t in enumerate(bank.terms):
            u[j,0]=float(F(t.ticket*t.head.reserve,total*t.head.total))
            for k,n in t.head.extra:u[j,k+1]=float(F(t.ticket*n,total*t.head.total))
        # Every term initially has positive mass from actual bank.
        # Float underflow/refusal never changes exact certificate.
        if np.any(u.sum(axis=1)<=0):raise Refused('numeric positive term mass unresolved')
        u/=u.sum();seen=set();bestvalue=-float('inf');mask=[np.flatnonzero(y==k)for k in range(K)]
        # One full source MM-FW step uses actual positive numerator
        # and denominator; no artificial priors or probability claims.
        cost=8*m*J+7*J*(K+1)+5*m
        def value(u):
            t=u.sum(axis=1);d=B@t;x=(1-alpha)*d+alpha*e*(H@u[:,0]);x+=alpha*v*np.sum(H*u[:,y+1].T,axis=1)
            if np.any(d<=0)or np.any(x<=0)or not np.isfinite(x).all()or not np.isfinite(d).all():raise Refused('numeric positive complete ratio unresolved')
            return t,d,x,float(np.dot(count,np.log(x/d)))
        while perf_counter()<end and W.n+cost<=W.cap:
            W.charge(cost,kind='actual all-use numeric compatibility MM proposal');t,d,x,val=value(u)
            if not isfinite(val):raise Refused('numeric true ratio unresolved')
            if val>bestvalue:bestvalue=val;best=u.copy()
            h=count/x;c=B.T@(count/d);g=np.repeat(((1-alpha)*(B.T@h)-c)[:,None],K+1,axis=1);g[:,0]+=alpha*(H.T@(h*e))
            for k,I0 in enumerate(mask):
                if len(I0):g[:,k+1]+=alpha*(H[I0].T@(h[I0]*v[I0]))
            j,b=np.unravel_index(int(np.argmax(g)),g.shape);gap=float(g[j,b]-np.sum(u*g));stats['numeric_MM_tangent_gap_bits']=max(0.,1.5*gap)
            if 1.5*gap<=8.:break
            # Deterministic actual one-byte source proposal fingerprint
            # (not a convergence certificate or fixed ratio gap).
            scale=1+3*N*(K+1)//16
            key=tuple(int(round(x*scale))for x in u.flat)
            if key in seen:break
            A.add(1+len(key));seen.add(key)
            q=(1-alpha)*B[:,j]
            if b==0:q=q+alpha*e*H[:,j]
            else:q=q+alpha*v*H[:,j]*(y==b-1)
            dx=q-x;pen=float(c[j]-np.dot(t,c));lo=0.;hi=1.;z=.5
            while perf_counter()<end:
                W.charge(m,kind='actual numeric concave MM line');p=x+z*dx
                if np.any(p<=0):hi=z
                else:
                    h0=float(np.dot(count,dx/p)-pen)
                    if 1.5*max(0.,h0*(hi-z),-h0*(z-lo))<=8.:break
                    if h0>0:lo=z
                    else:hi=z
                z0=(lo+hi)/2.
                if not lo<z0<hi:break
                z=z0
            if not 0<z<1:break
            w=(1-z)*u;w[j,b]+=z
            if np.array_equal(w,u)or np.any(w.sum(axis=1)<=0):break
            u=w;stats['numeric_iterations']+=1
        if best is None:return Result((bank,),U,dict(stats,route='exact bank fallback'),reason)
    except (Refused,WorkRefused,MemoryError,OverflowError,ValueError,FloatingPointError,ImportError)as e0:reason=str(e0)
    finally:A.close()
    if best is None:return Result((bank,),U,dict(stats,route='exact bank fallback'),reason)
    # Exact binary64 rationalization. Every retained term mass positive
    # remains; per-term channel ceil adds <=K+1 actual tickets incl
    # old-answer reserve. Numerator >=D old, denominator <=D(1+eps)
    # old with eps=(K+1)/(D min_t). This <8-bit debt is for the
    # numeric point ONLY, not true MM/global optimum.
    V=tuple(tuple(F(float(x))for x in r)for r in best);Z=min(sum(r,F(0))for r in V if any(r));D=1+floor_frac(F(3*N*(K+1),16)/Z)
    S={max(1,D)};w=127
    while w<D:S.add(w);w=128*(w+1)-1
    out={bank.terms:bank}
    for n in sorted(S):
        T=[]
        for t,r in zip(bank.terms,V):
            if not any(r):continue
            q=[ceil(n*x)for x in r];q[0]=max(1,q[0]);v=AnswerRow(q[0],tuple((i,z)for i,z in enumerate(q[1:])if z));T.append(Term(sum(q),t.axes,v))
        M=Bank(bank.arity,T);out[M.terms]=M
    stats['physical_rounding_banks']=len(out);return Result(tuple(out.values()),U,dict(stats,route='numeric MM-FW + actual finite tickets'),reason)


def floor_frac(x):return x.numerator//x.denominator


@dataclass(frozen=True)
class Priced:
    bank:object
    model:object
    cp:bytes
    score:dict
    paid:tuple


def price_banks(C,banks,rate,base,Builder,*,physical=None,required=0,death=True):
    """Exact actual source point and whole JCT1 CP pricing. Candidate
    compatible shape/state compression is exact all-context. Optional
    actual one-term death proposals (not all-subset exclusion). No
    independent replay/acceptance here; return best complete offers.
    """
    P=C.P;seen=set();R=[];A=Arena(P.L)
    def put(B):
        if B.terms in seen:return None
        A.add(1+sum(1+sum(len(a.wire())for a in t.axes)+len(t.head.wire())for t in B.terms));seen.add(B.terms)
        M=compile_axes(Model(base,C.K,C.R,B,rate),Builder,P.L);cp=M.wire()
        if physical is not None and len(cp)>physical:return None
        s=C.score(B,rate);fee=8*(len(cp)-len(base))*P.S;l,h=s['joint'];q=Priced(B,M,cp,s,(l-fee,h-fee));A.add(1+len(cp));R.append(q);return q
    reason=None
    try:
        for B in banks:put(B)
        if death and R:
            while True:
                Z=max(R,key=lambda q:q.paid[0]);old=Z.paid[0]
                for i in range(len(Z.bank.terms)):
                    put(Bank(Z.bank.arity,Z.bank.terms[:i]+Z.bank.terms[i+1:]))
                if max(q.paid[0]for q in R)<=old:break
    except REFUSALS as e:reason=str(e)
    finally:A.close()
    return tuple(sorted(R,key=lambda q:(-q.paid[0],len(q.cp),q.cp))),reason
