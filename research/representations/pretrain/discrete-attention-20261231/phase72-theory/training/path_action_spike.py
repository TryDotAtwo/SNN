"""PAC1 exact singleton categorical spike/gate optimization.

Cheap proper row subset search at all offered canonical widths, with a
continuous all-row tangent certificate from its actual decoded anchor.
No corpus or learned precision assumption.
"""
from path_action_controller import *
from operator_syntax_fit import ceil_log2
from math import ceil

def spike_profiles(D,e,B):
    R=Counter();V=[Counter()for _ in range(D.C)]
    for(b,y,I,n),v in zip(D.obs,e):
        if not v:continue
        B.take();R[-v]+=n;V[y][-v]-=n;V[y][v*(1/b[y]-1)]+=n
    G=[]
    for y in range(D.C):
        P=R.copy();P.update(V[y]);G.append(tuple((a,n)for a,n in P.items()if n))
    return G

def spike_product(P,k,den,B):
    u=F(1)
    for a,n in P:u=B.powmul(u,1+F(k,den)*a,n)
    return u

def spike_adjacent(P,k,den,B):
    v=F(1)
    for a,n in P:v=B.powmul(v,(den+(k+2)*a)/(den+k*a),n)
    return v

def odd_tariffs(den):
    """Primitive odd positive k < den. All actual row fee plateaus
    depend only on ULEB(k), since dense/bitmap fixed at width b."""
    lo=1;hi=127
    while lo<den:
        a=lo+(lo%2==0);b=min(hi,den-1);b-=b%2==0
        if a<=b:yield a,b
        lo=hi+1;hi=(hi+1)*128-1

def spike_fit(D,e,A,base,widths,B):
    """Best nonzero singleton overlay (may be unpaid locally),
    exact all canonical widths and odd gate tickets if complete."""
    C=D.C;G=spike_profiles(D,e,B);best=None;paid=F(0);rawbest=F(0);ncheck=nleaf=0;complete=True;reason=None
    try:
        for b in sorted(set(widths)):
            if B.bits is not None and b>B.bits:raise Refuse('spike denominator operand cap')
            den=1<<b
            for j,P in enumerate(G):
                l=0;h=den//2-1
                while l<h:
                    x=(l+h)//2;k=2*x+1;ncheck+=1
                    if spike_adjacent(P,k,den,B)>1:l=x+1
                    else:h=x
                opt=2*l+1
                for a,z in odd_tariffs(den):
                    k=min(max(opt,a),z);T=tuple(k if i==j else 0 for i in range(C));M=Model(base,C,A,b,T);raw=spike_product(P,k,den,B);f=len(M.wire())-len(base);v=B.powmul(raw,F(1,1<<(8*f)));nleaf+=1
                    if v>paid:best,paid,rawbest=M,v,raw
    except Refuse as e0:complete=False;reason=str(e0)
    return best,paid,rawbest,dict(complete=complete,reason=reason,adjacent_exact=ncheck,tariff_finalists=nleaf,scope='all singleton spike rows at offered canonical dyadic widths')

def tangent_upper(D,e,M,raw_anchor,B):
    """Whole continuous simplex raw upper from any positive feasible
    anchor z=tickets/den. max linear tangent over sum(z)<=1.
    Actual paid upper subtracts minimum nonzero physical row fee.
    Directed integer ceiling of 1.5*delta is conservative (<1 extra bit).
    """
    C=D.C;den=1<<M.bits;z=tuple(F(k,den)for k in M.tickets);t=sum(z);G=[F(0)]*C;common=F(0)
    for(p,y,I,n),w in zip(D.obs,e):
        if not w:continue
        B.take();q=(1-w*t)*p[y]+w*z[y];x=n*w/q;G[y]+=x;common+=x*p[y]
    G=tuple(v-common for v in G);delta=max(F(0),max(G))-sum(a*b for a,b in zip(G,z))
    if delta<0:raise AssertionError('simplex tangent')
    k=ceil(F(3,2)*delta);f=min_fee(M.base,C,M.actions)
    if B.bits is not None and abs(k-8*f)>B.bits:raise Refuse('tangent bound shift cap')
    U=raw_anchor*F(2)**(k-8*f)
    return U,delta

def precision_bound(D):
    """Finite universal bound on canonical denominator bits for any
    strictly paid PAC1 dyadic row, from actual target-loss/code envelope.
    Very conservative, not a tractability claim.
    """
    H=sum(n*ceil_log2(1/p[y])for p,y,I,n in D.obs);E=H//8
    if E<=0:return dict(positive_possible=False,code_bytes_upper=E,max_bits=0)
    U=sum(F(n,p[y])for p,y,I,n in D.obs)
    # dense/bitmap use b packed bits at least. Sparse ULEB each k <
    # 2**(7E), K < C*2**(7E). Strict gain>8 requires (3/2)U*K/2**b>8.
    k=max(0,ceil_log2(F(3,16)*U*D.C));b=max(8*E,7*E+k)
    return dict(positive_possible=True,code_bytes_upper=E,max_bits=b,scope='all canonical dyadic rows, any deterministic path map, strict paid gain only')

def fit_spike_bank(D,base,bits,bank,J,B,*,full=False):
    """Exact spike menu fit, optionally full rows when continuous
    certificate cannot exclude. Strict whole actual decoded acceptance.
    """
    t=perf_counter();best=Model(base,D.C,{});score=F(1);complete=J['complete'];full_complete=J['complete'];solved=zero=pruned=fullsolved=continuous=0;H=[]
    try:
        Q=[]
        for e,(w,A)in bank.items():
            u,g=occupancy_upper(D,e,A,base,B)
            if max(g)<=0:zero+=1;continue
            if u<=score:pruned+=1;continue
            Q.append((u,e,A))
        Q.sort(key=lambda x:x[0],reverse=True)
        for u,e,A in Q:
            if u<=score:pruned+=1;continue
            M,s,raw,R=spike_fit(D,e,A,base,bits,B);solved+=1;H.append(R)
            if not R['complete']:complete=False;full_complete=False
            if M is not None and s>score:
                X=Model.read(M.wire(),base,D.C);q=D.replay(X,B)
                if q!=s:raise AssertionError('actual whole spike replay')
                best,score=X,q
            if set(bits)=={1}:
                # Only one positive ticket allowed at denominator2.
                continue
            if M is not None:
                try:
                    U,d=tangent_upper(D,e,M,raw,B)
                    if min(u,U)<=score:continuous+=1;continue
                except Refuse:
                    if B.cap is not None and B.work>B.cap:raise
            if not full:full_complete=False;continue
            X,s,R=best_readout(D,e,A,base,bits,B,score);fullsolved+=1;H.append(R)
            if not R['complete']:full_complete=False
            if X is not None and s>score:
                X=Model.read(X.wire(),base,D.C);q=D.replay(X,B)
                if q!=s:raise AssertionError('actual whole categorical replay')
                best,score=X,q
    except Refuse:complete=False;full_complete=False
    return best,score,dict(spike_complete=complete,full_complete=full_complete,full_requested=full,spike_solved=solved,full_rows_solved=fullsolved,continuous_certified=continuous,zero_credit_classes=zero,bound_pruned=pruned,actual_bytes=len(best.wire()),work=B.work,peak_named_records=B.peak,seconds=perf_counter()-t,scope='full canonical widths only if full_complete; spike subset otherwise; positive exact actual decoded score',readout=H,precision_global_bound=precision_bound(D))

def learn_pair_spike(D,base,bits,*,full=False,method='join',work_cap=None,action_work_cap=None,record_cap=None,bit_cap=None,pair_cap=None,deadline=float('inf')):
    from path_action_pair import pair_bank
    t=perf_counter();cap=work_cap if action_work_cap is None else action_work_cap if work_cap is None else min(work_cap,action_work_cap)
    A=Budget(cap,record_cap,deadline,bit_cap);bank,J=pair_bank(D,base,A,pair_cap=pair_cap,method=method);B=Budget(work_cap,record_cap,deadline,bit_cap);B.work=A.work;B.peak=A.peak
    X,s,H=fit_spike_bank(D,base,bits,bank,J,B,full=full);H.update(action_bank=J,total_seconds=perf_counter()-t,action_work=A.work)
    return X,s,H

