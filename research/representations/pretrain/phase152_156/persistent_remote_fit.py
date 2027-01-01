"""Actual source-only operation proposals from native directed remote
interaction panel. Full BPX1 code callback and strict source score
remaining authority; no raw/test/replay here.

- exact neutral expected-log row counts (all actual uses)
- exact robust quadratic cold + pair curvature proposal in 2D proper
  binary affine diamond; general tied group eigen/gradient proposals
- nonenumerative proper ticket amplitudes and actual table/sparse code
- Pareto witnesses for paid Jensen lower and genuine coupling signal
No arbitrary remote groups/lag family; actual groups from source panel.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from itertools import product
from math import lcm
from collections import defaultdict
from latent_role_program import Op
from role_table_fit import optimum,row_value,field_ok
from role_library_fit import table_programs,Family
from role_shared_row_bank import row_codebook
from predictive_state_operations import Refused,ticks
from reward_transducer_search import Refuse
from morphology_raw_prequential import ln2_ticks
from persistent_cold_reward import ZERO,add,sub,mul,ceil,floor
from persistent_independent_interaction import two_parameter_direction,Quadratic
from pim_gate_select import pred,succ
from causal_native_package import u

def fmul(a,v):return mul(a,(F(v),F(v)))
def primitive(a,b,field_bits):
    """Actual equal law table or Walsh codec, exact proper reserve."""
    a,b=F(a),F(b)
    if abs(a)+abs(b)>=1:return None
    A=(Op.table(1,(a+b,a-b)),Op.sparse(1,(((),a),((0,),b))))
    E=tuple(q for q in A if field_ok(q,field_bits))
    return min(E,key=lambda q:(len(q.wire()),q.wire()))if E else None
def affine(op):
    a,b=op.eval((1,)),op.eval((-1,));return (a+b)/2,(a-b)/2

def source_families(P):
    A={}
    for g,m in P.moments.items():
        d,R=m.counts('soft')
        A[g]=Family(g,'actual remote',1,m.n,d,R,('binary observed role',))
    return A

def aggregate(P):
    """One shared operation across ALL actual groups, no double
    counting. Aggregate exact D and pair curvature under tied a,b."""
    g=('shared',);keys=((g,'a'),(g,'b'));D={0:ZERO,1:ZERO};K={};V=[ZERO]*3;m=None
    I=[0 if k[1]=='a'else 1 for k in P.keys]
    for i,z in P.cold.items():D[I[i]]=add(D[I[i]],z)
    for (i,j),z in P.pair.items():
        k=tuple(sorted((I[i],I[j])));K[k]=add(K.get(k,ZERO),z)
    for k,z in P.moments.items():m=z if m is None else m+z
    for k,X in P.curvature.items():
        for j,z in enumerate(X):V[j]=add(V[j],z)
    from persistent_remote_native import NativePanel
    return NativePanel(Quadratic(keys,D,K,P.events),{g:m},{g:tuple(V)}),g

def full_quadratic(P,theta):
    d,c=P.value(theta);v=P.detached_square(theta)
    h=(c[0]-v[1]/2,c[1]-v[0]/2)
    return add(d,h)

def joint_two(P,g,amplitude=F(1)):
    """Exact robust SECOND-ORDER log-source proposal over |a|+|b|≤A.
    All four sign triangles, endpoints/edge/interior stationary
    roots of quadratic. No full raw optimality claim.
    """
    A=F(amplitude)
    if not 0<A<=1:raise ValueError('actual proper contrast diamond')
    I={k:i for i,k in enumerate(P.keys)};a=I[g,'a'];b=I[g,'b']
    D=P.cold;K=P.pair;v=P.curvature[g]
    x=sub(K.get((a,a),ZERO),fmul(v[0],F(1,2)))
    y=sub(K.get((b,b),ZERO),fmul(v[2],F(1,2)))
    z=sub(K.get(tuple(sorted((a,b))),ZERO),v[1])
    best=(F(0),{(g,'a'):F(0),(g,'b'):F(0)})
    def edge(c2,c1):
        E={F(0),A}
        if c2<0:E.add(max(F(0),min(A,-c1/(2*c2))))
        return E
    for s,t in product((1,-1),repeat=2):
        X=x[0];Y=y[0];Z=z[0]if s*t>0 else-z[1]
        U=D.get(a,ZERO)[0]if s>0 else-D.get(a,ZERO)[1]
        V=D.get(b,ZERO)[0]if t>0 else-D.get(b,ZERO)[1]
        E={(r,F(0))for r in edge(X,U)}|{(F(0),r)for r in edge(Y,V)}
        # hypotenuse y=A−x
        E.update((r,A-r)for r in edge(X+Y-Z,Z*A-2*Y*A+U-V))
        det=4*X*Y-Z*Z
        if det:
            p=(Z*V-2*Y*U)/det;q=(Z*U-2*X*V)/det
            if p>=0 and q>=0 and p+q<=A:E.add((p,q))
        for p,q in E:
            T={(g,'a'):s*p,(g,'b'):t*q};v0=full_quadratic(P,T)[0]
            if v0>best[0]:best=v0,T
    return best

def direction_profile(Fams,theta):
    """Actual expected log robust coefficients for a common
    amplitude alpha on a fixed proper row direction."""
    D=defaultdict(lambda:[F(0),F(0)])
    for g,f in Fams.items():
        a=F(theta.get((g,'a'),0));b=F(theta.get((g,'b'),0))
        if abs(a)+abs(b)>1:raise ValueError('actual unit contrast direction')
        for j,C in f.fractions().items():
            v=a+b*(1 if j==0 else -1)
            for t,(l,h)in zip((1,-1),C):
                q=t*v;z=D[q];z[0]+=l;z[1]+=h
    return tuple((q,a,b)for q,(a,b)in D.items()if q and b)

def jensen_profile_value(P,a,bits):
    lo=hi=F(0);a=F(a)
    if not 0<=a<1:raise ValueError('actual strict finite amplitude')
    for c,l,h in P:
        x,y=ticks(1+a*c,bits)
        lo+=(l if c>0 else h)*x;hi+=(h if c>0 else l)*y
    return floor(lo),ceil(hi)

def derivative(P,a,bits,W):
    S=1<<bits;lo=hi=0
    for c,l,h in P:
        q=(l if c>0 else h)*c*S/(1+a*c)
        lo+=floor(q);hi+=ceil(q)
        W.charge(1,len(P),'actual all-use Jensen direction derivative')
    return F(lo,S),F(hi,S)
def amplitude_root(P,field_bits,bits,W,*,gap_ticks):
    """Concave robust lower expected-log direction, actual rational
    separation or caller physical score resolution. No integer sweep."""
    B=(1<<field_bits)-1
    if B<2:return F(0),F(0)
    l=F(0);h=F(B-1,B)
    a,b=derivative(P,l,bits,W)
    if b<=0:return l,l
    a,b=derivative(P,h,bits,W)
    if a>=0:return h,h
    while h-l>=F(1,B*B):
        m=(l+h)/2;a,b=derivative(P,m,bits,W)
        if a>0:l=m
        elif b<0:h=m
        else:break
        # Exact natural-log tangent slack over surviving bracket.
        e=max(F(0),-a*(m-l),b*(h-m))
        if gap_ticks is not None and ceil(e*F(3,2)*(1<<bits))<=gap_ticks:break
    return l,h

def round_row(p,D):
    """Positive integer tickets preserve every component probability
    ≥(1−2/D) p. Strict reserve; uniform path loss bound."""
    if D<2 or not 0<=p<=1:raise ValueError('actual positive ticket row')
    a=max(1,ceil((D-2)*p));b=max(1,ceil((D-2)*(1-p)))
    if a+b>D:raise ArithmeticError('actual strict round ticket mass')
    # Allocate remaining integer tickets to closer first cell.
    q=max(a,min(D-b,floor(D*p+F(1,2))))
    return F(2*q-D,D)

def ticket_tables(theta,groups,N,field_bits,W):
    """Actual physical denominator tiers and positive rounding.
    D=3+floor(3N/8) gives full actual path loss<8 bits, independent
    of hidden persistence, if actual field cap admits. Smaller
    width tiers explicit proposals; no global library exclusion."""
    C=(1<<field_bits)-1
    if C<2:return
    D=min(C,3+3*N//8);width=len(u(D));den={2,D}
    den.update(min(D,(1<<(7*k))-1)for k in range(1,width+1))
    exact={};all_exact=True
    for g in groups:
        a=F(theta.get((g,'a'),0));b=F(theta.get((g,'b'),0))
        q=primitive(a,b,field_bits)
        if q is None:all_exact=False;break
        exact[g]=q
    if all_exact:yield exact
    seen=set()
    for d in sorted(den):
        if not 2<=d<=C:continue
        E={}
        for g in groups:
            a=F(theta.get((g,'a'),0));b=F(theta.get((g,'b'),0))
            p=round_row((1+a+b)/2,d);q=round_row((1+a-b)/2,d)
            op=primitive((p+q)/2,(p-q)/2,field_bits)
            if op is None:break
            E[g]=op
        else:
            k=tuple((g,op.wire())for g,op in E.items())
            if k not in seen:
                seen.add(k);W.charge(len(E),len(seen)+len(E),'actual rounded proper emitted row code');yield E

def detached_bounds(P,theta,bits):
    """True directed same-public-detached log-likelihood bracket
    from actual D and second moment. Does NOT lower bound joint."""
    R=max(abs(F(theta.get((g,'a'),0)))+abs(F(theta.get((g,'b'),0)))for g in P.moments)
    if not 0<=R<1:raise ValueError('actual strict proper detached direction')
    D,_=P.value(theta);V=P.detached_square(theta)
    l=D[0]-V[1]/(2*(1-R));h=D[1]-V[0]/(2*(1+R))
    k=bits+max(abs(l.numerator).bit_length(),l.denominator.bit_length(),
               abs(h.numerator).bit_length(),h.denominator.bit_length())
    S=1<<k;a,b=ln2_ticks(k)
    return floor(l*F(S,b if l>=0 else a)*(1<<bits)),ceil(h*F(S,a if h>=0 else b)*(1<<bits))

def detached_amplitude(P,theta,field_bits,bits,W):
    """Concave rigorous detached lower along an actual direction:
    αD−α²V/[2(1−αR)]. Derivative monotone, exact rational bracket.
    This is a strong public confidence proposal, not latent gain."""
    R=max(abs(F(theta.get((g,'a'),0)))+abs(F(theta.get((g,'b'),0)))for g in P.moments)
    D,_=P.value(theta);V=P.detached_square(theta);d,v=D[0],V[1]
    if d<=0 or not R:return (F(0),)
    B=(1<<field_bits)-1
    if B<2:return (F(0),)
    l=F(0);h=F(B-1,B)
    # Here R<=1 actual normalized direction.
    def der(a):return d-v*a*(2-R*a)/(2*(1-R*a)**2)
    if der(h)>=0:return (h,)
    while h-l>=F(1,B*B):
        m=(l+h)/2;q=der(m);W.charge(1,kind='actual detached-moment amplitude')
        if q>0:l=m
        elif q<0:h=m
        else:return(m,)
        # Exact one physical byte lower-objective resolution from
        # tangent at m, not an empirical rate step.
        e=max(F(0),-q*(m-l),q*(h-m))
        if e*F(3,2)<=8:break
    return l,h,(l+h)/2

def amplitude_offers(P,Fams,theta,field_bits,bits,W):
    """Source-derived amplitude candidates from exact all-use
    Jensen and exact ACTUAL cold/pair curvature. Curvature proposal
    only; actual full native source scorer decides. Rational ticket
    quantization physically materialized later.
    """
    D,C=P.value(theta);H=P.full_curvature(theta)
    B=(1<<field_bits)-1
    if B<2:return
    L,R=amplitude_root(direction_profile(Fams,theta),field_bits,bits,W,gap_ticks=8*(1<<bits))
    E={L,R,(L+R)/2,*detached_amplitude(P,theta,field_bits,bits,W)}
    # Actual second-order optimum along direction (robust lower or
    # upper center) and boundary if positive pair curvature.
    for d,h in ((D[0],H[0]),(D[1],H[1])):
        if d>0 and h<0:E.add(max(F(0),min(F(1),-d/(2*h))))
    if C[0]>0 or H[0]>0:E.add(F(1))
    # Positive primitive rate nearest per physical width needed by
    # source sufficient D (not all integer values). Physical row
    # ticket approximation also offers valid strict boundary.
    for q in tuple(E):
        if q<=0:continue
        for r in (pred(min(q,F(B-1,B)),B-1,B,W),succ(min(q,F(B-1,B)),B-1,B,W)):
            if r is not None and 0<r<1:E.add(r)
    for a in sorted(E):
        if 0<a<=1:yield {k:a*v for k,v in theta.items()}

def own_table_offers(P,Fams,field_bits,bits,W,table_records):
    """Actual pooled/global or per semantic group Jensen table
    candidate. Individual widths charged; final shared library
    physical bit cost separately. No arbitrary family keys."""
    if len(Fams)==1:
        g,f=next(iter(Fams.items()))
        for op in table_programs(1,f.fractions(),W,bits,field_bits,table_records):
            yield {g:op}
    else:
        # True data-born scalar codebook; use actual shared row rates
        # across all selected semantic recipe groups, not manual bins.
        rates,R=row_codebook(tuple(Fams.values()),field_bits,bits,W)
        A={}
        for g,f in Fams.items():
            C=f.fractions();q=[]
            for j in(0,1):
                x=C.get(j,((F(0),F(0)),(F(0),F(0))))
                z=max(rates,key=lambda r:(row_value(x,r,bits)[0],-abs(r),r))
                q.append(z)
            op=primitive((q[0]+q[1])/2,(q[0]-q[1])/2,field_bits)
            if op is None:return
            A[g]=op
        yield A

def directions(P,Fams,W,physical=None):
    """Actual source endogenous directions: cold proper row optimum,
    covariance and full quadratic, exact global 2D; for arbitrary
    actual shared recipe groups, numeric eigen proposals validated
    by exact directed source score. No fixed lag/directions supplied."""
    E=[]
    T={}
    for g,f in Fams.items():
        X=f.fractions();a=optimum(X.get(0,((F(0),F(0)),(F(0),F(0)))))[0];b=optimum(X.get(1,((F(0),F(0)),(F(0),F(0)))))[0]
        T[g,'a']=(a+b)/2;T[g,'b']=(a-b)/2
    if any(T.values()):E.append(('cold rows',T))
    if len(Fams)==1:
        g=next(iter(Fams));c,t=two_parameter_direction(P.quadratic,((g,'a'),(g,'b')))
        if c>0:E.extend((('pair direction',t),('pair opposite',{k:-v for k,v in t.items()})))
        z,t=joint_two(P,g)
        if z>0:E.append(('joint quadratic',t))
    else:
        # Group cells from actual accepted semantic recipe IDs.
        # Dense eigensolver only if actual memory/work admitted.
        try:
            import numpy as np
            n=len(P.keys)
            if physical is None:raise Refused('actual eigensolver physical admission required')
            physical.admit(8*4*n*n);W.charge(n*n*n,n*n,'actual coupling covariance numeric eigensolver work proxy')
            K=P.quadratic.matrix();vals,V=np.linalg.eigh(K);v=V[:,-1]
            raw={k:F(float(q))for k,q in zip(P.keys,v)}
            m=max(abs(raw[g,'a'])+abs(raw[g,'b'])for g in Fams)
            if m:
                for s in(1,-1):
                    t={k:s*v/m for k,v in raw.items()}
                    if P.value(t)[1][0]>0:E.append(('shared covariance eigendirection',t))
        except(Refused,Refuse,MemoryError,ValueError):pass
    return tuple(E)

def propose(P,old,build,bits,field_bits,W,*,table_records,physical=None,cp_cap=None,also_global=True):
    """Actual full CP repricing of finite endogenous operations.
    build(dict(actual semantic group->Op), shared bool)->portable CP.
    When shared=True, map has one actual operation; caller uses BPX1
    shared old provider. Per-group keys must be actual source recipe
    identities. Exact source Jensen lower, pair/cold/curvature as
    separate objectives. Pareto representatives, not true raw rank.
    """
    if type(old)is not bytes:raise ValueError('actual strongest corrected old CP')
    B={};reason=None;seen=set();N=P.events
    def offer(Q,Fams,ops,origin,shared):
        T={}
        for g,op in ops.items():
            a,b=affine(op);T[g,'a']=a;T[g,'b']=b
        if not any(T.values()):return
        key=(shared,tuple((g,ops[g].wire())for g in Fams))
        if key in seen:return
        cp=build(ops,shared)
        if cp is None:return
        if hasattr(cp,'wire'):cp=cp.wire()
        if type(cp)is not bytes or len(cp)<len(old):raise ValueError('actual retained-old full portable candidate')
        if cp_cap is not None and len(cp)>cp_cap:return
        seen.add(key);W.charge(1,len(seen),'actual complete remote operator CP')
        l=h=0
        for g,f in Fams.items():
            op=ops[g]
            for j,C in f.fractions().items():
                a,b=row_value(C,op.eval((1 if j==0 else -1,)),bits);l+=a;h+=b
        f=8*(len(cp)-len(old))*(1<<bits);d,c=Q.value(T);z=full_quadratic(Q,T)
        det=detached_bounds(Q,T,bits)
        R=dict(cp=cp,origin=origin,shared=shared,ops=ops,jensen=(l,h),paid_jensen_lower=l-f,
               detached_moment_bounds=det,detached_paid_lower=det[0]-f,
               cold=d,pair=c,full_quadratic=z,fee=f)
        # Distinct scientific objectives. A pair-only witness is not
        # a paid likelihood certificate; root selects exact replay.
        _,lnhi=ln2_ticks(bits)
        full=z[0]-F(f*lnhi,1<<(2*bits))
        V={'paid Jensen':(l-f,-len(cp)),
           'paid detached moment lower':(det[0]-f,-len(cp)),
           'full quadratic priority':(full,-len(cp))}
        if full>0 and c[0]>0:V['pair coupling with positive full priority']=(c[0],-len(cp))
        for k,v in V.items():
            if k not in B or v>B[k][0]:B[k]=(v,R)
    try:
        Qs=[(P,len(P.moments)==1)]
        if also_global and len(P.moments)>1:Qs.insert(0,(aggregate(P)[0],True))
        for Q,shared in Qs:
            Fams=source_families(Q)
            for ops in own_table_offers(Q,Fams,field_bits,bits,W,table_records):offer(Q,Fams,ops,'source row table',shared)
            for name,T in directions(Q,Fams,W,physical):
                for V in amplitude_offers(Q,Fams,T,field_bits,bits,W):
                    for ops in ticket_tables(V,Fams,Q.events,field_bits,W):offer(Q,Fams,ops,name,shared)
    except(Refused,Refuse,MemoryError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    A={r['cp']:r for v,r in B.values()}
    return dict(candidates=tuple(A.values()),best_by_objective={k:r for k,(v,r)in B.items()},
                actual_priced=len(seen),reason=reason,
                scope='source Jensen lower and exact cold/pair/second-order proposals; full decoded native joint/DET/HARD/confidence authority')


