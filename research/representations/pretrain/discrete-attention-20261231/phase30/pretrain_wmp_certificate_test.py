from wmp_cert import *
from mixture_test import points
from random import Random
import json
def exported(P,E,W,k,fees,fixed=31):
    return dict(arm='constructed_control',D=sum(k),K=len(k),incumbent=k,wire_fixed_bytes=fixed,
        active_bytes=fees,actual_wire_bytes=fixed+sum(c for c,n in zip(fees,k)if n),
        row_count=sum(W),unique_rows=len(P),exact_source_sha='not_a_source',module_sha='not_a_module',
        scope='constructed exact control',rows=[dict(p=[[str(v.numerator),str(v.denominator)]for v in p],
                    exponents=e,weight=w)for p,e,w in zip(P,E,W)])
def direct(P,E,W,k):
    z=F(1)
    for p,e,w in zip(P,E,W):
        d=tuple(F(2)**x for x in e);z*=(dot(tuple(a*b for a,b in zip(p,d)),k)/dot(d,k))**w
    return z
def run():
    R=Random(621);S=Counter()
    for rep in range(80):
        K=R.randrange(2,5);D=R.randrange(2,9);old=tuple([D]+[0]*(K-1))if rep%2 else tuple([0,D]+[0]*(K-2))
        P=[];E=[];W=[];gates=[tuple(R.randrange(-2,3)for j in range(K))for i in range(1+R.randrange(3))]
        for i in range(2+R.randrange(7)):
            p=[F(R.randrange(9),8)for j in range(K)]
            if dot(p,old)==0:p[next(j for j,x in enumerate(old)if x)]=F(1,8)
            P.append(tuple(p));E.append(R.choice(gates));W.append(1+R.randrange(3))
        # Common p scale and common gate offset create SAME relative row.
        P.append(tuple(v/2 for v in P[0]));E.append(tuple(e+9 for e in E[0]));W.append(2)
        P.append((F(1,4),)*K);E.append(gates[0]);W.append(1)
        fee=[R.randrange(5)for j in range(K)];M=Matrix(exported(P,E,W,old,fee))
        assert M.old_raw.fraction()==direct(P,E,W,old)
        L,U=(0,)*K,(D,)*K;K0=points(L,U,D);A=Anchor(M,old,L,U,None);B=Anchor(M,old,L,U,F(1,100))
        V={k:direct(P,E,W,k)/direct(P,E,W,old)*F(2)**(8*(M.old_bytes-M.cost(k)))for k in K0}
        for k,v in V.items():
            assert M.relative(k).fraction()==v;S['relative_scores']+=1
        C0=Anchor(M,old,L,U,None,'winner')
        for k in K0:
            a=prod((dot(c,k)/dot(d,k))**w for d,c,w in A.groups)
            b=prod((dot(c,k)/dot(d,k))**w for d,c,w in C0.groups)
            assert b<=a;S['partition_pointwise']+=1
        for L0,U0 in ((L,U),((0,)*K,tuple(R.randrange(1,D+1)for j in range(K)))):
            z=box(L0,U0,D)
            if z is None:continue
            l,u=z;G=points(l,u,D)
            assert M.wire_lower(l,u)<=min(M.cost(k)for k in G)
            G0=tuple(F(R.randrange(-9,10),7)for j in range(K));gg=F(1)-min(dot(G0,k)for k in G)
            ok,p,pc,x,xc=vertex_envelope(M,powers((),0),gg,G0,l,u,M.old_bytes,500000,Counter())
            assert ok
            Z={k:(gg+dot(G0,k))**M.W*F(2)**(8*(M.old_bytes-M.cost(k)))for k in G}
            assert p.fraction()==max(Z.values())
            z0=[v for k,v in Z.items()if M.cost(k)<=M.old_bytes]
            assert (pc is None and not z0)or (pc is not None and pc.fraction()==max(z0))
            S['vertex_envelopes']+=1
            for a in (A,B,C0):
                ub,uc,_=a.bound(l,u,2,1<<K,M.old_bytes,Counter(),vertex_pairs=50000)
                assert ub.fraction()>=max(V[k]for k in G)
                z=[V[k]for k in G if M.cost(k)<=M.old_bytes]
                if z:assert uc is not None and uc.fraction()>=max(z)
                else:assert uc is None
                S['box_uppers']+=1
        # Bound rounded root independent group inflation against exact group max.
        exact=powers(((max(dot(a,k)/dot(d,k)for k in K0),w)for d,a,w in A.groups),0)
        rounded=powers(((max(dot(a,k)/dot(d,k)for k in K0),w)for d,a,w in B.groups),0)
        e=log2_interval(quotient(rounded,exact),F(1,10**7));assert e[1]<=F(1,100)
        S['rounding_certificates']+=1
        cap=M.old_bytes;z=search(M,B,2*len(K0)+1,None,1<<K,2,cap,vertex_pairs=100000)
        assert z['certified']and z['cap_certified']
        assert z['best'].fraction()==max(V.values())
        assert z['best_cap'].fraction()==max(v for k,v in V.items()if M.cost(k)<=cap)
        q=search(M,B,1,None,0,0,cap)
        assert q['best'].fraction()<=max(V.values())<=q['upper'].fraction()
        assert q['best_cap'].fraction()<=max(v for k,v in V.items()if M.cost(k)<=cap)<=q['upper_cap'].fraction()
        S['global_both_optima']+=1;S['honest_cutoffs']+=int(not q['certified']or not q['cap_certified'])
        S['grouped_rows_saved']+=M.log['export_rows']-M.log['relative_rows']
    # Pure constant-score matrix, base ticket zero allowed, exact code only.
    M=Matrix(exported([(F(1,3),F(1,3),F(1,3))],[(0,10,-4)],[5],(0,2,2),[0,5,9]))
    A=Anchor(M,M.old,(0,)*3,(4,)*3,F(1,100))
    z=search(M,A,1,None,8,0,M.old_bytes);assert z['certified'] and z['kbest']==(4,0,0)
    assert z['best'].fraction()==F(2)**(8*14)
    # Directed log bounds exact powers of 2, signed decimal rounding.
    assert log2_interval(powers(((F(1,8),7),(F(16),2)),3),F(1,100))[:2]==(F(-16),F(-16))
    assert decimal_out(F(-1,300),3,False)=='-0.004' and decimal_out(F(-1,300),3,True)=='-0.003'
    return dict(S,constant_zero_base=True)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
