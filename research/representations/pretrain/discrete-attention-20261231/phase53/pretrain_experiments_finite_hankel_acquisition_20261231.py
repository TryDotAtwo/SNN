"""Finite raw prefix Hankel acquisition and robust near-anchor tickets.
No raw corpus or hidden labels, exact reference/empirical interval contract.
"""
from fractions import Fraction as F
from collections import defaultdict
from math import lcm
from renewal_inverse import Basis
from stateful_renewal_inverse import mm,solve,inverse,primitive
from anchor_terminal_inverse import interval_grid
from positive_hull import Observable,close,pack
from predictive_reset import vm,Process

def prefix_table(P,L):
    if type(L)!=int or L<0:raise ValueError("length horizon")
    P=tuple({bytes(w):F(x)for w,x in a.items()}for a in P)
    if not P:raise ValueError("contexts")
    out=[]
    for a in P:
        if a.get(b'')!=1 or any(not 0<=x<=1 or len(w)>L for w,x in a.items()):raise ValueError("prefix masses")
        a={w:x for w,x in a.items()if x};z=defaultdict(F)
        for w,x in a.items():
            if w:
                if w[:-1]not in a:raise ValueError("prefix support")
                z[w[:-1]]+=x
        if any(x!=z[w]for w,x in a.items()if len(w)<L):raise ValueError("prefix consistency")
        out.append(a)
    return tuple(out)

class SparseBasis:
    def __init__(self):self.b={}
    def add(self,v):
        v={i:F(x)for i,x in v.items()if x}
        for i,row in sorted(self.b.items()):
            q=v.get(i,0)
            if q:
                for j,x in row.items():
                    y=v.get(j,0)-q*x
                    if y:v[j]=y
                    elif j in v:del v[j]
        if not v:return False
        i=min(v);q=v[i];self.b[i]={j:x/q for j,x in v.items()};return True

def finite_hankel(P,n):
    """Complete exact prefix table <=2n-1 and valid hidden/rank bound n.
    Sparse observed support only; omitted cells are CERTIFIED zero."""
    if type(n)!=int or n<1:raise ValueError("state bound")
    L=2*n-1;P=prefix_table(P,L);C=len(P)
    H=tuple((c,w)for c,a in enumerate(P)for w in sorted(a,key=lambda w:(len(w),w))if len(w)<n)
    ids={h:i for i,h in enumerate(H)};cols=defaultdict(dict);splits=0
    for c,a in enumerate(P):
        for w,p in a.items():
            for k in range(max(0,len(w)-n+1),min(n-1,len(w))+1):
                cols[w[k:]][ids[(c,w[:k])]]=p;splits+=1
    B=SparseBasis();S=[]
    for s in sorted(cols,key=lambda z:(len(z),z)):
        if B.add(cols[s]):
            S.append(s)
            if len(S)>n:return {"status":"incompatible_rank_bound"}
    r=len(S);assert S[0]==b''
    B=Basis(r);W=[]
    for c,w in H:
        if B.add(tuple(P[c].get(w+s,F(0))for s in S)):W.append((c,w))
        if len(W)==r:break
    assert len(W)==r
    A=tuple(tuple(P[c].get(s,F(0))for s in S)for c in range(C))
    H0=tuple(tuple(P[c].get(w+s,F(0))for s in S)for c,w in W)
    I=inverse(H0);assert I is not None
    alpha=tuple(sorted(set(x for d in P for w in d for x in w)))
    T={x:mm(I,tuple(tuple(P[c].get(w+bytes([x])+s,F(0))for s in S)for c,w in W))for x in alpha}
    R=Observable(T,A)
    if R.rank!=r:return {"status":"incompatible_reduced_rank"}
    checks=0
    for c,a in enumerate(P):
        for w,p in a.items():
            if R.event(c,w)!=p:return {"status":"incompatible_visible_event","context":c,"word":w}
            checks+=1
    return {"status":"identified_under_rank_premise","observable":R,"rank":r,"histories":tuple(W),"probes":tuple(S),"sparse_hankel_entries":splits,"candidate_rows":len(H),"candidate_columns":len(cols),"visible_checks":checks}

def exact_prefix_grid(P,n,T_A,T,eta,*,common=None):
    """Complete empirical prefix table from length-L trajectories,
    uniform absolute error on all prefix cylinders, true sample support.
    Recover each exact rational before Hankel factorization."""
    L=2*n-1;P=prefix_table(P,L);eta=F(eta)
    if any(type(x)!=int or x<1 for x in(n,T_A,T))or eta<0:raise ValueError("resources")
    if common is None:D_A=T_A;D=T**n
    else:
        # Externally known common source denominator and common
        # transition denominator (not merely a bound).
        D_A,D=common
        if any(type(x)!=int or x<1 for x in(D_A,D)):raise ValueError("grid")
    Q=D_A*D**L
    if eta>=F(1,Q):return {"status":"unresolved_unseen_support","den_bound_bits":Q.bit_length()}
    out=[];cells=0
    for c,a in enumerate(P):
        row={}
        for w,x in a.items():
            if not w:row[w]=F(1);continue
            q=D_A*D**len(w)
            if common is None:z=interval_grid(x-eta,x+eta,q)
            else:
                lo=max(F(0),x-eta)*q;hi=min(F(1),x+eta)*q;u=-((-lo.numerator)//lo.denominator);v=hi.numerator//hi.denominator
                z=()if u>v else(F(u,q),)if u==v else(F(u,q),F(v,q))
            if len(z)!=1:return {"status":"incompatible"if not z else"unresolved_prefix_grid","context":c,"word":w,"den_bound_bits":q.bit_length()}
            if not z[0]:return {"status":"incompatible_empirical_support"}
            row[w]=z[0];cells+=1
        out.append(row)
    try:z=finite_hankel(out,n)
    except ValueError:return {"status":"incompatible_prefix_consistency"}
    return z|{"grid_cells":cells,"den_bound_bits":Q.bit_length()}

def empirical_prefix(samples,L):
    out=[]
    for sample in samples:
        sample=tuple(sample)
        if not sample or any(len(w)<L for w in sample):raise ValueError("fixed observed horizon")
        a=defaultdict(int)
        for w in sample:
            for i in range(L+1):a[w[:i]]+=1
        out.append({w:F(x,len(sample))for w,x in a.items()})
    return prefix_table(out,L)

def dot(a,b):return sum(x*y for x,y in zip(a,b))

def spa(rows,n):
    """Proposal only on measured rows. Exact residual max to find
    independent indices; robust volume certificate later is authority."""
    res=list(rows);sel=[]
    for _ in range(n):
        norm=[dot(a,a)for a in res];j=max(range(len(rows)),key=lambda i:(norm[i],-i))
        if not norm[j]:return None
        q=res[j];d=norm[j];sel.append(j);new=[]
        for a in res:
            g=dot(a,q)/d;new.append(tuple(x-g*y for x,y in zip(a,q)))
        res=new
    return tuple(sel)

def maxvolume(X,n,*,swap_cap=None):
    """Finite exact measured determinant-increasing row/column swaps.
    The chosen basis is not asserted globally max-volume or pure."""
    R=spa(X,n)
    if R is None:return None
    S=spa(tuple(tuple(X[i][j]for i in R)for j in range(len(X[0]))),n)
    assert S is not None
    swaps=0
    while True:
        B=tuple(tuple(X[i][j]for j in S)for i in R);I=inverse(B);assert I is not None
        Y=tuple(tuple(a[j]for j in S)for a in X)
        W=mm(Y,I)
        rows=max(((abs(a[k]),i,k)for i,a in enumerate(W)for k in range(n)),key=lambda p:(p[0],-p[1],-p[2]))
        Z=mm(I,tuple(X[i]for i in R));cols=max(((abs(a[j]),k,j)for k,a in enumerate(Z)for j in range(len(X[0]))),key=lambda p:(p[0],-p[2],-p[1]))
        if max(rows[0],cols[0])<=1 or swap_cap is not None and swaps>=swap_cap:break
        if rows[0]>=cols[0]:
            q=list(R);q[rows[2]]=rows[1];R=tuple(q)
        else:
            q=list(S);q[cols[1]]=cols[2];S=tuple(q)
        swaps+=1
    return R,S,I,swaps

def compatible(P,M,A,eta,L):
    """All observed and first missing prefix edges. Descendants of a
    missing edge have smaller true mass, estimate0, so no enumeration."""
    n=len(A[0]);checks=0
    for c,a in enumerate(P):
        children=defaultdict(set)
        for v in a:
            if v:children[v[:-1]].add(v[-1])
        q=[(b'',A[c])]
        while q:
            w,h=q.pop();p=sum(h);checks+=1
            if abs(p-a[w])>eta:return False,checks
            if len(w)==L:continue
            obs=children[w]
            for x in set(M)|obs:
                z=w+bytes([x]);g=vm(h,M[x])if x in M else (F(0),)*n
                if z in a:q.append((z,g))
                else:
                    checks+=1
                    if sum(g)>eta:return False,checks
    return True,checks

def robust_anchor(P,n,T_A,T,eta,anchor_depth,anchor_mass,*,probe_depth=None,alpha=tuple(range(256)),swap_cap=None,certificate="auto"):
    """Local exact low-bit recovery under finite true anchor coverage:
    n actual states, pure history per state length<=anchor_depth and
    mass>=anchor_mass, full observable rank, uniform raw prefix error.
    Unknown anchor identities and emission/transition rows.
    """
    eta=F(eta);m=F(anchor_mass);J=n-1 if probe_depth is None else probe_depth
    if any(type(x)!=int or x<1 for x in(n,T_A,T))or type(anchor_depth)!=int or anchor_depth<0 or type(J)!=int or J<0 or not 0<m<=1 or eta<0:raise ValueError("resources")
    if certificate not in("auto","determinant","negative_mass"):raise ValueError("certificate route")
    L=anchor_depth+J+1;P=prefix_table(P,L)
    if m<=2*eta:return {"status":"unresolved_anchor_coverage"}
    alpha=tuple(sorted(set(alpha)))
    if any(type(x)!=int or not 0<=x<256 for x in alpha):raise ValueError("byte alphabet")
    if any(x not in alpha for a in P for w in a for x in w):raise ValueError("declared alphabet")
    H=tuple((c,w,p)for c,a in enumerate(P)for w,p in sorted(a.items(),key=lambda v:(len(v[0]),v[0]))if len(w)<=anchor_depth and p>=m-eta)
    if len(H)<n:return {"status":"unresolved_history_count"}
    # Sparse observed continuation probe menu. No claim unseen probes
    # impossible; robust full pivot certifies sufficient selected ones.
    S={b''}
    for a in P:
        for w in a:
            for k in range(max(0,len(w)-J),min(anchor_depth,len(w))+1):S.add(w[k:])
    S=tuple(sorted(S,key=lambda w:(len(w),w)))
    if len(S)<n:return {"status":"unresolved_probe_count"}
    X=tuple(tuple(P[c].get(w+s,F(0))/p for s in S)for c,w,p in H)
    z=maxvolume(X,n,swap_cap=swap_cap)
    if z is None:return {"status":"unresolved_measured_rank"}
    ri,si,I,swaps=z;anchors=tuple(H[i]for i in ri);probes=tuple(S[j]for j in si);Y=tuple(tuple(a[j]for j in si)for a in X)
    delta=tuple(min(F(1),2*eta/p)for c,w,p in H)
    mass_abs=sum(abs(I[j][k])for j,s in enumerate(probes)if s for k in range(n))
    e=max(delta[i]*mass_abs for i in ri)
    coeff=mm(Y,I);U=max(sum(abs(x)for x in a)+d*mass_abs for a,d in zip(coeff,delta))
    out={"histories":len(H),"probe_menu":len(S),"anchors":anchors,"probes":probes,"measured_inverse":I,"swaps":swaps,"e":e,"U":U}
    if e>=1:return out|{"status":"unresolved_pivot_error"}
    rho=((1-e)/U)**n
    # Determinant and direct negative-mass certificates are independent.
    # For a true pure anchor, gamma=e_j P^-1 in the TRUE candidate
    # mixture basis has row sum1. If negmass(gamma)<=D<1 then some
    # candidate row has state-j probability>=1/(1+D), uniquely matched.
    D=max(sum(max(F(0),-x)for x in a)+d*mass_abs+(sum(abs(x)for x in a)+d*mass_abs)*e/(1-e)for a,d in zip(coeff,delta))
    cuts=[]
    if certificate!="determinant"and D<1:cuts.append((D/(1+D),"negative_mass"))
    if certificate!="negative_mass"and rho*rho>F(1,2)and rho+rho**4>1:cuts.append((1-rho*rho,"determinant"))
    out=out|{"negative_mass_upper":D,"rho":rho}
    if not cuts:return out|{"status":"unresolved_anchor_purity"}
    eps,method=min(cuts);out["purity_certificate"]=method
    da=tuple(delta[i]for i in ri);Berr=tuple(F(0)if not s else max(da)+eps for s in probes)
    M={};grids=0
    for x in alpha:
        C=tuple(tuple(P[c].get(w+bytes([x])+s,F(0))/p for s in probes)for c,w,p in anchors)
        Q=mm(C,I);rows=[]
        for i,a in enumerate(Q):
            r=[]
            for k,val in enumerate(a):
                d=sum(abs(I[j][k])*(da[i]+eps+Berr[j])for j in range(n))
                g=interval_grid(val-d,val+d,T)
                if len(g)!=1:return out|{"status":"incompatible"if not g else"unresolved_local_kernel_grid","rho":rho,"purity_tv":eps,"byte":x,"row":i,"column":k,"radius":d}
                r.append(g[0]);grids+=1
            rows.append(tuple(r))
        if any(any(a)for a in rows):M[x]=tuple(rows)
    A=[]
    Q=mm(tuple(tuple(a.get(s,F(0))for s in probes)for a in P),I)
    for c,a in enumerate(Q):
        r=[]
        for k,val in enumerate(a):
            d=sum(abs(I[j][k])*(Berr[j]+(eta if s else 0))for j,s in enumerate(probes))
            g=interval_grid(val-d,val+d,T_A)
            if len(g)!=1:return out|{"status":"incompatible"if not g else"unresolved_source_grid","context":c,"radius":d,"rho":rho}
            r.append(g[0]);grids+=1
        A.append(tuple(r))
    A=tuple(A)
    try:
        if any(sum(primitive(a))>T_A for a in A)or any(sum(primitive(tuple(x for m in M.values()for x in m[i])))>T for i in range(n)):raise ValueError("ticket total")
        Process(M,A)
    except ValueError:return out|{"status":"incompatible_caps"}
    ok,checks=compatible(P,M,A,eta,L)
    if not ok:return out|{"status":"incompatible_full_prefix","compatibility_checks":checks}
    return out|{"status":"identified_under_anchor_premises","rho":rho,"purity_tv":eps,"initial":A,"kernels":M,"grid_cells":grids,"compatibility_checks":checks}

def grid_gap(x,Q):
    """Distance to nearest other rational in [0,1] with denom<=Q."""
    x=F(x);a,b=x.numerator,x.denominator
    if not 0<=x<=1 or b>Q:raise ValueError("grid center")
    if b==1:prev=x-F(1,Q);nxt=x+F(1,Q)
    else:
        r=pow(a,-1,b);q=r+(Q-r)//b*b;prev=F((a*q-1)//b,q)
        r=(-r)%b;q=r+(Q-r)//b*b;nxt=F((a*q+1)//b,q)
    return min(abs(x-y)for y in(prev,nxt)if 0<=y<=1)

def fixed_center_tolerance(P,n,T_A,T,anchor_depth,anchor_mass,*,probe_depth=None,alpha=tuple(range(256))):
    """Analytical conditional error tolerance for an ACTUAL FIXED
    measured anchor proposal with nonnegative convex coordinates and
    exact grid centers. Not probability of obtaining such measurements.
    No iterative tuning or second fit. Helps diagnose proof conditioning.
    """
    J=n-1 if probe_depth is None else probe_depth;L=anchor_depth+J+1
    P=prefix_table(P,L);m=F(anchor_mass)
    H=tuple((c,w,p)for c,a in enumerate(P)for w,p in sorted(a.items(),key=lambda v:(len(v[0]),v[0]))if len(w)<=anchor_depth and p>=m/2)
    S={b''}
    for a in P:
        for w in a:
            for k in range(max(0,len(w)-J),min(anchor_depth,len(w))+1):S.add(w[k:])
    S=tuple(sorted(S,key=lambda w:(len(w),w)))
    if len(H)<n or len(S)<n:return {"status":"unresolved_basis"}
    X=tuple(tuple(P[c].get(w+s,F(0))/p for s in S)for c,w,p in H);z=maxvolume(X,n)
    if z is None:return {"status":"unresolved_basis"}
    ri,si,I,swaps=z;anchors=tuple(H[i]for i in ri);probes=tuple(S[j]for j in si);Y=tuple(tuple(a[j]for j in si)for a in X)
    coeff=mm(Y,I)
    if any(min(a)<0 or sum(a)!=1 for a in coeff):return {"status":"not_convex_fixed_centers"}
    Sabs=sum(abs(I[j][k])for j,w in enumerate(probes)if w for k in range(n))
    R0=max(2*Sabs/p for c,w,p in H);E0=max(2*Sabs/p for c,w,p in anchors);eps=R0+E0
    # D(eta)=eta(R0+E0)/(1-eta E0), purity TV<=eta(R0+E0).
    # D<1 iff eta(R0+2E0)<1.
    limit=m/2
    if R0+2*E0:limit=min(limit,1/(R0+2*E0))
    b=tuple(F(0)if not w else max(2/p for c,u,p in anchors)+eps for w in probes)
    for x in alpha:
        C=tuple(tuple(P[c].get(w+bytes([x])+v,F(0))/p for v in probes)for c,w,p in anchors)
        Q=mm(C,I)
        for i,a in enumerate(Q):
            for k,x0 in enumerate(a):
                if not 0<=x0<=1 or x0.denominator>T:return {"status":"not_grid_fixed_centers"}
                r=sum(abs(I[j][k])*(2/anchors[i][2]+eps+b[j])for j in range(n))
                if r:limit=min(limit,grid_gap(x0,T)/r)
    Q=mm(tuple(tuple(a.get(s,F(0))for s in probes)for a in P),I)
    for a in Q:
        for k,x0 in enumerate(a):
            if not 0<=x0<=1 or x0.denominator>T_A:return {"status":"not_grid_fixed_centers"}
            r=sum(abs(I[j][k])*(b[j]+int(bool(s)))for j,s in enumerate(probes))
            if r:limit=min(limit,grid_gap(x0,T_A)/r)
    return {"status":"fixed_center_sufficient_error","strict_eta_bound":limit,"histories":len(H),"probes":probes,"anchors":anchors,"R0":R0,"E0":E0}
