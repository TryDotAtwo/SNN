"""Actual one-role latest-forest tied coefficient all-rate search.

Positive Bernstein coefficients from proper independent edge mixture.
No raw/new observer. Complete whole continuous rate enclosure is a
stronger exclusion than finite physical menu; otherwise explicit
unresolved frontier. Every rational candidate priced actual CP.
"""
from array import array
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction as F
from math import comb
from heapq import heappush,heappop
from role_chain_score import kind,box_ticks
from latent_role_program import Op
from predictive_state_operations import Refused,ticks

def convolution(a,b,W,cap):
    n=len(a)+len(b)-1
    if n>cap:raise Refused("actual forest Bernstein coefficient extent")
    W.charge(len(a)*len(b),n,"actual positive forest coefficient convolution")
    c=[0]*n
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):
                if y:c[i+j]+=x*y
    return tuple(c)
def poly_add(a,b):
    if len(a)!=len(b):raise AssertionError("actual homogeneous polynomial degree")
    return tuple(x+y for x,y in zip(a,b))
def poly_scale(a,c):return tuple(c*x for x in a)
def branch(a,b,sign,parent):
    # unnormalized uniform latent sum: inactive edge => a+b,
    # active deterministic sign parity => 2 chosen child.
    q=poly_add(a,b);r=a if sign*parent==1 else b
    return (q[0],)+tuple(q[i]+2*r[i-1]for i in range(1,len(q)))+(2*r[-1],)

class FrozenMeans:
    def __init__(self,G,M,means,W,bits,physical=None):
        if not 2<=bits<=62:raise ValueError("actual packed mean grid")
        self.S=1<<bits;self.bits=bits;self.lo=array('q');self.hi=array('q')
        if physical is not None:physical.admit(16*G.N)
        for i in range(G.N):
            a,b=means.get(i);l,h=box_ticks(a,b,self.S)
            if not -self.S<=l<=h<=self.S:raise ValueError("actual directed mean")
            self.lo.append(l);self.hi.append(h);W.charge(1,2*len(self.lo),"actual frozen signed mean box")
    def get(self,i):return F(self.lo[i],self.S),F(self.hi[i],self.S)

def coefficients(G,M,X,sign,side,W,cap):
    """Each returned component (W_k, exponent), with exact positive
    homogeneous coefficients and denominator 2^((grid_bits+1)*size).
    Sparse forest only. No signed endpoint substitution."""
    k,t=kind(M)
    if k!="latest"or sign not in(-1,1)or side not in(-1,1):raise Refused("actual latest forest Bernstein route")
    D={};roots=[];records=0;S=X.S
    for i in range(G.N-1,-1,-1):
        p=int(G.parent[i]);a,b=D.pop(i,((1,),(1,)));records-=0 if a==(1,)and b==(1,)else len(a)+len(b)
        l,h=X.lo[i],X.hi[i];x,y=(S+l,S-h)if side<0 else(S+h,S-l)
        a=poly_scale(a,x);b=poly_scale(b,y)
        # Polynomial degree at completed node = number descendant
        # edges; size = degree+1 for this exact tree.
        if p<0:roots.append((poly_add(a,b),(X.bits+1)*len(a)));records+=len(a)
        else:
            u=branch(a,b,sign,1);v=branch(a,b,sign,-1)
            old=D.get(p)
            if old is not None:
                records-=len(old[0])+len(old[1]);u=convolution(old[0],u,W,cap);v=convolution(old[1],v,W,cap)
            D[p]=(u,v);records+=len(u)+len(v)
        if records>cap:raise Refused("actual retained positive forest coefficient cap")
        W.charge(1,records,"actual forest Bernstein coefficient message")
    if D or sum(len(q)for q,e in roots)!=G.N:raise AssertionError("actual complete forest coefficient extent")
    return tuple(roots)
def standard(P):
    return tuple(tuple(F(w,comb(len(A)-1,i)*(1<<e))for i,w in enumerate(A))for A,e in P)
def upper(P,bits,W):
    z=0
    for A in P:
        q=max(A)
        if q<=0:return None
        z+=ticks(q,bits)[1];W.charge(1,kind="actual Bernstein component upper")
    return z
def evaluate(P,a,bits,W,side):
    # Actual homogeneous positive polynomial at exact rational alpha.
    c,d=a.numerator,a.denominator;s=d-c;z=0
    for A,e in P:
        n=len(A)-1
        v=sum(w*c**i*s**(n-i)for i,w in enumerate(A));den=(1<<e)*d**n
        W.charge(len(A),kind="actual positive polynomial rate evaluation")
        if not v:return None
        l,h=ticks(F(v,den),bits);z+=l if side<0 else h
    return z
def split(A,W):
    a=list(A);L=[a[0]];R=[a[-1]]
    while len(a)>1:
        W.charge(len(a)-1,kind="actual Bernstein half-subdivision")
        a=[(x+y)/2 for x,y in zip(a,a[1:])];L.append(a[0]);R.append(a[-1])
    return tuple(L),tuple(reversed(R))
def split_all(P,W):
    A=[];B=[]
    for q in P:
        l,r=split(q,W);A.append(l);B.append(r)
    return tuple(A),tuple(B)
def code(M,t):
    return replace(M,ops=(Op.sparse(1,(((0,),t),)),))
def cutoff_bytes(M,calls):
    """Existential finite physical width cutoff for exact true law:
    two positive branch ticket rounding with <8 bit raw regret.
    No need to know true maximizing alpha. Continuous bound may
    already exclude all rates before finite width search."""
    from causal_native_package import u
    from latent_role_program import signed
    D=3+(3*calls)//8
    A=M.ops[0];n0=len(A.wire())
    n=n0-len(u(A.den))-len(signed(A.data[0][1]))+len(u(D))+len(u(2*D))
    z=M.payload_bytes-(len(u(n0))+n0)+(len(u(n))+n)
    return D,z
def optimize(G,M,means,W,bits,*,coefficient_records,frontier_records,incumbent_lower,acceptance_upper,cp_cap=None,physical=None,global_paid_upper=None,progress=None):
    """Complete continuous exclusion if every signed interval bound
    falls at/below actual incumbent LOWER. Any actually verified
    lower > acceptance upper is offered. Otherwise frontier/precision
    unresolved. No arbitrary iteration threshold; W and explicit
    actual coefficient/frontier resource contracts."""
    if any(type(x)is not int or x<1 for x in(coefficient_records,frontier_records))or incumbent_lower>acceptance_upper:raise ValueError("actual source rate contract")
    X=FrozenMeans(G,M,means,W,bits,physical);S=1<<bits;minfee=8*min(code(M,F(1,2)).payload_bytes,code(M,-F(1,2)).payload_bytes)*S
    D,cut=cutoff_bytes(M,G.called);best=incumbent_lower;winner=None;Q=[];seq=0;retained=0;processed=0;unresolved=None
    Plo={};Phi={};done_sign=set();whole=global_paid_upper;initial={};pruned=None;coefficient_live=0
    def record_prune(U):
        nonlocal pruned
        if U is not None:pruned=U if pruned is None else max(pruned,U)
    def paid(P):
        q=upper(P,bits,W);return None if q is None else min(q-minfee,whole)if whole is not None else q-minfee
    def push(sign,l,h,P,initial_node=False):
        nonlocal seq,retained,unresolved
        U=paid(P)
        if initial_node:initial[str(sign)]=U
        if U is None or U<=best:record_prune(U);return
        n=sum(map(len,P))
        if retained+n>frontier_records:
            unresolved=U if unresolved is None else max(unresolved,U);return
        seq+=1;heappush(Q,(-U,seq,sign,l,h,P,n));retained+=n
    try:
        for sign in(1,-1):
            if coefficient_records<=coefficient_live:raise Refused("actual total positive coefficient cap")
            P=coefficients(G,M,X,sign,1,W,coefficient_records-coefficient_live)
            Phi[sign]=P;coefficient_live+=sum(len(A)for A,e in P)
            done_sign.add(sign);push(sign,F(0),F(1),standard(P),True)
            # If entire signed rate domain excluded, no need retain
            # raw polynomial or build its lower side.
            if initial[str(sign)] is None or initial[str(sign)]<=best:
                coefficient_live-=sum(len(A)for A,e in Phi.pop(sign))
        while Q:
            neg,j,s,l,h,P,n=heappop(Q);retained-=n;U=-neg
            if U<=best:record_prune(U);continue
            # Retain this bound on any resource refusal before both
            # child intervals have been accounted for.
            pending=U
            try:
                if s not in Plo:
                    if coefficient_records<=coefficient_live:raise Refused("actual total positive coefficient cap")
                    Plo[s]=coefficients(G,M,X,s,-1,W,coefficient_records-coefficient_live);coefficient_live+=sum(len(A)for A,e in Plo[s])
                a=(l+h)/2;C=code(M,s*a)
                if C.payload_bytes<=cut and(cp_cap is None or len(C.old)+C.payload_bytes<=cp_cap):
                    r=evaluate(Plo[s],a,bits,W,-1);q=evaluate(Phi[s],a,bits,W,1);fee=8*C.payload_bytes*S
                    if r is not None and r-fee>best:
                        best=r-fee;winner=(C,r,q,fee)
                        if progress is not None:progress(best,C.payload_bytes,processed)
                processed+=1
                # Continuous semantic bound can exclude even physically
                # impossible rates; if it doesn't, keep interval live.
                if retained+3*n>frontier_records:raise Refused("actual parent and two child Bernstein frontier cap")
                A,B=split_all(P,W);push(s,l,a,A);push(s,a,h,B);pending=None
            except (Refused,MemoryError):
                unresolved=U if unresolved is None else max(unresolved,U);break
    except (Refused,MemoryError):
        if len(done_sign)<2:unresolved=whole if unresolved is None else max(unresolved,whole)if whole is not None else None
        return dict(complete=False,status="source Bernstein preparation refused",winner=winner,lower=best,upper=whole,
            processed=processed,coefficient_cutoff_bytes=cut,rounding_denominator=D,
            initial_signed_upper=initial,pruned_upper_max=pruned,upper_certificate=whole)
    all_bounds=[*(-q[0]for q in Q),*(()if unresolved is None else(unresolved,)),*(()if pruned is None else(pruned,))]
    U=max(all_bounds)if all_bounds else None
    # If no frontier/unresolved survives above best, bound certifies
    # all continuous signed rates with minimum physical tariff.
    complete=U is None or U<=best
    return dict(complete=complete,status="all-rate enclosure"if complete else"explicit unresolved rate frontier",
        winner=winner,lower=best,upper=U,upper_certificate=U,initial_signed_upper=initial,pruned_upper_max=pruned,
        processed=processed,frontier=len(Q),coefficient_cutoff_bytes=cut,
        rounding_denominator=D,acceptance_possible=best>acceptance_upper)

