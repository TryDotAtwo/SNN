"""Actual PIM1 rounded joint operation/gate offers on one frozen old packet.
Compile actual positive-side rounded trace once, price rational gates
without integer enumeration. Independently replay selected decoded CP.
Unrounded positive-path bounds supply proposals, never acceptance/exclusion.
"""
from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from time import perf_counter
from causal_native_package import u,blob
from portable_predictive_instrument import Model,spec_wire,rounding_tariff
from pst_memory_bridge import Gate
from predictive_state_operations import Refused,ticks
from semantic_shared_renewal_io import Unresolved
from ctw_quant_row import predecessor
from joint_predictive_instrument import first_native_gate
from pim_gate_cells import Plan,NeutralCell,Edge,score_sparse

def floor(q):return q.numerator//q.denominator
def ceil(q):return -floor(-q)
def alpha(q):return q/(1+q)
def odds(a):return a/(1-a)

def derivative(P,q,side,bits,W):
    """Outward sum, no product of unrelated rational denominators."""
    a=alpha(q);l=h=0;S=1<<bits
    for z,n in P.D.items():
        r=z[side]-1;d=n*r/(1+a*r)*S
        l+=floor(d);h+=ceil(d)
        W.charge(1,len(P.D),'actual directed gate derivative')
    return F(l,S),F(h,S)

def envelope(P,q,side,bits,W):
    a=alpha(q);l=h=0
    for z,n in P.D.items():
        x,y=ticks(1+a*(z[side]-1),bits);l+=n*x;h+=n*y
        W.charge(1,len(P.D),'actual fixed cell log envelope')
    return l,h

def bracket(P,side,edge,cap,bits,W,gap=None):
    """Concave objective in alpha, expressed in odds. Monotone
    derivative brackets until physical denominator spacing or a
    directed ambiguous derivative. Tangent upper covers ambiguity."""
    l=F(0);h=min(F(cap),edge.hi)if edge.hi is not None else F(cap)
    if h<=0:return l,l,0,True
    a,b=derivative(P,l,side,bits,W);c,d=derivative(P,h,side,bits,W)
    if b<=0:return l,l,0,True
    if c>=0:return h,h,envelope(P,h,side,bits,W)[1],True
    sep=F(1,cap*cap);complete=True
    while h-l>=sep:
        m=(l+h)/2;a,b=derivative(P,m,side,bits,W)
        slack=max(F(0),-a*(alpha(m)-alpha(l)),b*(alpha(h)-alpha(m)))
        if gap is not None and ceil(slack*F(3,2)*(1<<bits))<=gap:
            complete=False;break # requested one-byte proposal tolerance, not exact maximizer
        if a>0:l=m
        elif b<0:h=m
        else:complete=False;break
    m=(l+h)/2;a,b=derivative(P,m,side,bits,W)
    U=envelope(P,m,side,bits,W)[1]
    # ln 2>2/3; tangent of concave natural log objective.
    slack=max(F(0),-a*(alpha(m)-alpha(l)),b*(alpha(h)-alpha(m)))
    return l,h,U+ceil(slack*F(3,2)*(1<<bits)),complete

def pred(q,A,B,W,strict=False):
    # A numerator, B denominator. Distinct reduced odds with
    # denominator <=B separated by >=1/B². Strict correction
    # only when q itself is representable; otherwise <= is <.
    if strict and q.denominator<=B and q.numerator<=A:q-=F(1,2*B*B)
    if q<=0:return None
    log=Counter();z=predecessor(B,A,q,1,log)
    W.charge(max(1,sum(log.values())),kind='actual primitive gate predecessor')
    return None if z is None else F(z[1],z[0])

def succ(q,A,B,W):
    if q<=0:return F(1,B)
    z=pred(1/q,B,A,W)
    return None if z is None else 1/z

def nearest(A,B,edge,br,W):
    h=min(F(A),edge.hi)if edge.hi is not None else F(A)
    top=pred(h,A,B,W,edge.hi==h and not edge.closed)
    if top is None:return ()
    lo=F(1,B)
    if lo>top:return ()
    E={lo,top}
    for q in (br[0],(br[0]+br[1])/2,br[1]):
        for v in (pred(q,A,B,W),succ(q,A,B,W)):
            if v is not None and lo<=v<=top and edge.contains(v):E.add(v)
    return tuple(sorted(E))

def cap_for(w,field_bits):return (1<<min(7*w,field_bits))-1

def common_fee(M,w,oldlen):
    """Exact physical CP byte difference for common gate width w.
    Grid ULEBs prefix-free: distinct lex ranks unchanged."""
    ds=tuple(u(d)for d in M.grids);K=tuple(sorted(set(ds)));rank={x:i for i,x in enumerate(K)}
    n=1+sum(len(x)+w for x in ds)
    m=1+len(u(len(K)))+sum(len(u(len(x)+w))+len(x)+w for x in K)+sum(len(u(rank[x]))for x in ds)
    k=min(n,m);z=spec_wire(M.grids,M.gates)
    return len(M.wire())-len(blob(z))+len(u(k))+k-oldlen

def aggregate(P):
    class A:pass
    a=A();a.D=Counter()
    for p in P:a.D.update(p.D)
    return a

def common_menu(C,field_bits,cp_cap,W,score_floor=0,gap=None):
    M=C.M;bits=C.bits;oldlen=len(M.old);cap=(1<<field_bits)-1
    E=Edge(None,True)
    for e in C.edge:E=E.meet(e)
    if not E.contains(F(1,cap)):return (),None
    P=aggregate(C.A)
    B0=bracket(P,0,E,cap,bits,W,gap);B1=bracket(P,1,E,cap,bits,W,gap)
    best=score_floor;upper=None;offers=[];seen=set();S=1<<bits;maxw=(field_bits+6)//7
    for w in range(2,2*maxw+1):
        fee=common_fee(M,w,oldlen)
        if cp_cap is not None and oldlen+fee>cp_cap:break
        ub=B1[2]-8*fee*S
        upper=ub if upper is None else max(upper,ub)
        if ub<=best:break
        for wa in range(max(1,w-maxw),min(maxw,w-1)+1):
            A=cap_for(wa,field_bits);B=cap_for(w-wa,field_bits)
            for q in set(nearest(A,B,E,B0,W))|set(nearest(A,B,E,B1,W)):
                if q in seen:continue
                seen.add(q);g=Gate(q.denominator,q.numerator);G=(g,)*len(M.gates)
                cp=replace(M,gates=G).wire();fee0=len(cp)-oldlen
                if cp_cap is not None and len(cp)>cp_cap:continue
                if fee0!=common_fee(M,len(g.wire()),oldlen):raise ArithmeticError('actual common PIM physical tariff')
                l,h=C.value(G,W);l-=8*fee0*S;h-=8*fee0*S
                offers.append((l,h,G));best=max(best,l)
    return tuple(offers),upper

def independent_menu(C,field_bits,W):
    """Per-mode gate proposals, actual coupled code/score authority,
    not global dictionary-price optimum."""
    if len(C.A)<2:return ()
    cap=(1<<field_bits)-1;G=[]
    for P,E in zip(C.A,C.edge):
        if not E.contains(F(1,cap)):return ()
        B=bracket(P,0,E,cap,C.bits,W)
        cand=set(nearest(min(127,cap),min(127,cap),E,B,W))|set(nearest(cap,cap,E,B,W))
        if not cand:return ()
        q=max(cand,key=lambda q:(envelope(P,q,0,C.bits,W)[0]-8*len(Gate(q.denominator,q.numerator).wire())*(1<<C.bits),-q))
        G.append(Gate(q.denominator,q.numerator))
    return (tuple(G),)

def path_menu(M,C1,N,field_bits,cp_cap,W,bits,dest_counts,L,admission_floor=None):
    """Unrounded first-native branch lower ranks finite gate
    proposals. It is not an empirical rounded bound unless the
    actual one-sided rounding tariff applies to this same model."""
    if C1 is None or not N:return ()
    c=F(C1)
    if c<=N:return ()
    # Optimize the explicit positive first-native truncation lower,
    # not an infinitesimal tangent. With N=1 the expression is
    # increasing; positive reserve and actual ticket cap give max.
    cap=(1<<field_bits)-1
    a=min(alpha(F(cap)),(c-N)/(N*(c-1))) if N>1 else alpha(F(cap))
    q=odds(a);maxw=(field_bits+6)//7;R={}
    tariff=rounding_tariff(M,tuple(dest_counts[t]for t in range(len(M.grids))),L)
    if admission_floor is not None:
        upper=(N-1)*ticks(1-a,bits)[1]+ticks(1+a*(c-1),bits)[1]
        upper-=tariff+8*(len(M.wire())-len(M.old))*(1<<bits)
        if upper<=admission_floor:return () # only exclusion of this admission certificate

    for w in range(2,2*maxw+1):
        fee=common_fee(M,w,len(M.old))
        if cp_cap is not None and len(M.old)+fee>cp_cap:break
        for wa in range(max(1,w-maxw),min(maxw,w-1)+1):
            A=cap_for(wa,field_bits);B=cap_for(w-wa,field_bits)
            for v in (pred(q,A,B,W),succ(q,A,B,W)):
                if v is None or v in R:continue
                g=Gate(v.denominator,v.numerator);G=(g,)*len(M.gates);a0=g.rate
                Q=replace(M,gates=G);cp=Q.wire()
                if cp_cap is not None and len(cp)>cp_cap:continue
                lower=(N-1)*ticks(1-a0,bits)[0]+ticks(1+a0*(F(C1)-1),bits)[0]
                lower-=tariff
                lower-=8*(len(cp)-len(M.old))*(1<<bits)
                R[v]=(lower,G)
    return ()if not R else(max(R.values(),key=lambda x:(x[0],-len(replace(M,gates=x[1]).wire()),-x[1][0].rate)),)

def fit(models,raw,O,packet,W,limits_factory,*,field_bits,profile_records,profile_bits,
        plan_records,cp_cap=None,score=score_sparse,reserve=None):
    """models iterable (neutral Model, optional actual C1 lower, tag).
    score(decoded,P,L)->((lo,hi),receipt), actual rounded source
    authority. Optional reserve(P,W) uses measured replay admission.
    Returns OFF or last independently verified strict paid gain.
    Other gates/structures unresolved."""
    if type(field_bits)is not int or field_bits<1:raise ValueError('actual physical gate field bit cap')
    old=packet.cp;bestcp=old;best=(0,0);besttag=None;rows=[];partial=False;all_upper=0
    for M,C1,tag in models:
        record={'tag':tag,'complete':False};rows.append(record);start=perf_counter()
        try:
            L=limits_factory(W);bits=L.log_bits;S=1<<bits
            if M.old!=old or any(g.a for g in M.gates):raise ValueError('actual neutral PIM structure/baseline')
            if cp_cap is not None and len(M.wire())>cp_cap:
                record.update(status='physical structure floor',complete=True);continue
            P=Plan(M,raw,O,packet,W,records=plan_records)
            C=NeutralCell(M,P,L,W,profile_records=profile_records,profile_bits=profile_bits,positive_modes=range(len(M.gates)))
            record.update(events=len(raw),informative=len(P.P),plan_bytes=P.bytes,cell=[(str(e.hi),e.closed)for e in C.edge],cell_stats=dict(C.stats))
            U=C.ceiling(W)-8*(len(M.wire())-len(old))*S;all_upper=max(all_upper,U);record['global_paid_upper']=U
            if U<=best[0]:
                record.update(status='all state/effect upper',complete=True);continue
            common,common_upper=common_menu(C,field_bits,cp_cap,W,best[0]);record['common_offers']=len(common);record['common_cell_upper']=common_upper
            offers=list(common)
            for G in independent_menu(C,field_bits,W):
                cp=replace(M,gates=G).wire()
                if cp_cap is not None and len(cp)>cp_cap:continue
                l,h=C.value(G,W);fee=8*(len(cp)-len(old))*S;offers.append((l-fee,h-fee,G))
            todo=[]
            if offers:
                l,h,G=max(offers,key=lambda x:(x[0],-len(replace(M,gates=x[2]).wire())))
                if l>best[0]:todo.append((l,h,G,True))
            for l,G in path_menu(M,C1,len(raw),field_bits,cp_cap,W,bits,P.dest,L):
                if any(G==x[2]for x in todo):continue
                if all(e.contains(F(g.a,g.b))for e,g in zip(C.edge,G)):
                    x,y=C.value(G,W);fee=8*(len(replace(M,gates=G).wire())-len(old))*S
                    if x-fee>best[0]:todo.append((x-fee,y-fee,G,True))
                else:
                    h=C.upper(G,W)-8*(len(replace(M,gates=G).wire())-len(old))*S
                    if h>best[0]:todo.append((l,h,G,False))
            todo.sort(key=lambda x:(x[0],x[1]),reverse=True);record['replays']=[];done=True
            for l,h,G,cell in todo:
                if h<=best[0]:continue
                if reserve is not None and not reserve(P,W):
                    partial=True;done=False;record['reason']='actual full replay reserve';break
                cp=replace(M,gates=G).wire()
                if cp_cap is not None and len(cp)>cp_cap:continue
                dec=Model.read(cp);(v,z),receipt=score(dec,P,limits_factory(W))
                fee=8*(len(cp)-len(old))*S;v-=fee;z-=fee
                if cell and (z<l or v>h):raise ArithmeticError('actual decoded rounded source/profile intervals disagree')
                record['replays'].append(dict(cell=cell,paid=(v,z),cp_bytes=len(cp),receipt=receipt))
                if v>best[0]:bestcp=cp;best=(v,z);besttag=tag
            record['complete']=done;record['status']='finite gate offers, not all gates/structures'
        except (Refused,Unresolved,MemoryError)as e:
            record['reason']=str(e);partial=True;all_upper=None;break
        finally:record['seconds']=perf_counter()-start
    return dict(cp=bestcp,paid=best,tag=besttag,rows=rows,partial=partial,offered_global_upper=all_upper,
                scope='supplied structures, positive rounded trace cells + first-branch proposals; other gates/grammar unresolved')
