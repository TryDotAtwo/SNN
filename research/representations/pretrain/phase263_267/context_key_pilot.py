"""Decision-first contextual incidence source pilot, no corpus IO.

First universal per-render support oracle (no graph). If this cannot
pay actual mandatory full CP, every contextual key operation over the
same actual separable donor/render is excluded. If open, acquire one
shared typed graph and stable complete source congruence. Then bound
ALL choices of one offered actual raw feature port per donor role and
ALL finite shared local-operation states/keys, with source role-wise
inverse-hit fractions; no Cartesian feature/label/architecture search.
Perfect new conditional answer, actual original-empty fallback, one
shared mixture vector across full source. Only an open bound warrants
building concrete paid graph-op candidates.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from math import ceil,isfinite
from time import perf_counter
from context_key_graph import Schema,Route,Port
from latent_rule_provenance import Arena
from predictive_state_operations import ticks,Refused as WorkRefused
from joint_latent_parse import Refused


def schema_from_recipes(G,bank,recipes,*,extra=(),namespace=0,target_field=1):
    """Actual declared prior routes from decoded donor atoms plus
    owner-supplied real semantic Ref ports (no guessed operation IDs).
    `extra`: iterable (route,tuple Port); all actual ports retained.
    """
    D=defaultdict(list)
    for r in recipes:
        r.validate(G,bank,target_field)
        for a in r.atoms:
            for ref,v in a.columns:D[a.route].append(Port(ref,namespace))
    for route,R in extra:
        for p in R:
            if not isinstance(p,Port):raise ValueError('actual declared context feature ports')
            D[route].append(p)
    return Schema(G,bank,target_field,tuple(Route(j,t,tuple(dict.fromkeys(R)))for (j,t),R in D.items()))


def old_boxes(old,current,answer):
    A=tuple(tuple(map(F,x))for x in(old,current,answer))
    if any(len(x)!=2 or not 0<x[0]<=x[1]<=1 for x in A):raise ValueError('actual aligned directed stopped target probabilities')
    return A


def oracle_upper(hit_counts,old,current,answer):
    """Complete independent donor hit existence per new expert. A
    contextual key may select any subset, even oracle selection here;
    a nonempty join cannot newly render absent original target.
    """
    b,p,a=old_boxes(old,current,answer);e=b[1]/p[0];h=1/(p[0]*a[0]);out=[F(1)]
    for n in hit_counts:
        if type(n)is not int or n<0:raise ValueError('actual complete independent render hit count')
        out.append(max(e,h if n else F(0)))
    return tuple(out)


def offered_ports(S,recipe):
    """Every actual declared feature port at each donor route, not an
    arbitrary new fixed feature family. Actual readout chooses one
    member/role; bound relaxes even per-event varying choices.
    """
    return tuple(S.D[a.route].ports for a in recipe.atoms)


def role_fractions(V,atom,ports,graph,C,frame,inv):
    """Factorized max over ALL declared feature ports and contextual
    colors for each inverse target map, one role at a time.
    Distinct raw feature stays part of actual projected tuple.
    """
    L=graph.L;W=graph.W;R=tuple(ref for ref,v in atom.columns);X=tuple(v for ref,v in atom.columns);k=1+len(inv);best=[F(0)]*(k-1);A=Arena(L);cells=rows_seen=0
    try:
        for p in ports:
            graph.schema.verify_feature(atom.route,p.ref,p.namespace);D={};B=Arena(L)
            try:
                with V.projected(atom.route,R+(p.ref,))as rows:
                    for row in rows:
                        W.charge(1+len(row)+k,kind='actual broad contextual role support');E={};ok=True
                        for v,w in zip(X,row):
                            if v in E and E[v]!=w:ok=False;break
                            E[v]=w
                        if not ok:continue
                        z=C.colors[graph.contexts[frame].nodes[p.namespace,row[-1]]];H=D.get(z)
                        if H is None:B.add(1+k);H=[0]*k;D[z]=H
                        H[0]+=1;rows_seen+=1
                        for j,Q in enumerate(inv,1):
                            if all(v not in Q or Q[v]==w for v,w in E.items()):H[j]+=1
                cells+=len(D)
                for H in D.values():
                    for j in range(1,k):best[j-1]=max(best[j-1],F(H[j],H[0]))
            finally:B.close()
        return tuple(best),dict(cells=cells,rows=rows_seen,ports=len(ports))
    finally:A.close()


def stable_upper(V,recipes,target,old,current,answer,graph,C,frame,token,*,port_options=None):
    """Complete per-frame perfect-answer upper for each actual recipe.
    All finite local equivariant operations on stable graph and ANY
    one offered raw feature Ref per role; arbitrary class alphabets and
    group ties relaxed. Refuse unsupported cyclic/general-render family
    instead of applying separable inverse-product theorem.
    """
    C.check(graph)
    if not C.stable or not 0<=frame<len(graph.contexts)or token!=graph.contexts[frame].token or tuple(V.fields)!=graph.contexts[frame].fields or not graph.schema.matches(V):
        raise ValueError('actual sealed stable and same prior source frame')
    R=tuple(recipes);P=tuple(offered_ports(graph.schema,r)for r in R)if port_options is None else tuple(port_options)
    if len(R)!=len(P):raise ValueError('actual complete recipe feature menu')
    b,p,a=old_boxes(old,current,answer);e=b[1]/p[0];out=[F(1)];stats=[];L=graph.L
    for r,options in zip(R,P):
        S=set()
        if r.render.op is not None or len(options)!=len(r.atoms):raise Refused('actual arbitrary renderer needs exact complete inverse fallback')
        for atom,F0 in zip(r.atoms,options):
            A={v for ref,v in atom.columns}
            if S&A or not F0:raise Refused('actual separable nonempty declared contextual donor ports required')
            S.update(A)
        H=Arena(L);I=[]
        try:
            for E in r.render.inverse(target,L):H.add(2+len(E)+sum(len(w)for w in E.values()));I.append(E)
            N=[];stat=Counter()
            for atom,F0 in zip(r.atoms,options):
                Q,s=role_fractions(V,atom,tuple(F0),graph,C,frame,I);N.append(Q);stat.update(s)
            z=F(0)
            for j in range(len(I)):
                h=F(1)
                for Q in N:h*=Q[j]
                z+=h
            z=min(F(1),z);out.append(max(e,z/(p[0]*a[0])));stats.append(dict(stat,inverse_maps=len(I)))
        finally:H.close()
    return tuple(out),tuple(stats)


@dataclass(frozen=True)
class Bound:
    upper:int
    paid_upper:int
    reference:tuple
    stats:dict


def shared_mixture_upper(rows,bits,W,L,*,fee_floor=0,required=0,seconds=None,expected_frames=None,complete=False):
    """Exact all-rate simplex tangent on actual expert upper rows.
    All experts may be mixed simultaneously with a SINGLE shared rate
    vector, preserving original-old empty law. Numeric EM only picks
    reference; any resource refusal retains certified neutral tangent
    or per-event oracle. No physical model/likelihood claim.
    `rows` actual (count,expert ratio upper tuple), first coordinate1.
    """
    if complete is not True or type(bits)is not int or bits<0 or type(fee_floor)is not int or seconds is not None and (not isfinite(seconds)or seconds<=0):raise ValueError('actual complete source mixture-bound contract')
    A=Arena(L);S=1<<bits;D=[];N=0;k=None;U=0;stats=Counter();end=W.end if seconds is None else min(W.end,perf_counter()+seconds)
    try:
        for n,R in rows:
            R=tuple(map(F,R));k=len(R)if k is None else k
            if type(n)is not int or n<=0 or len(R)!=k or not R or R[0]!=1 or min(R)<0:raise ValueError('actual nonnegative complete mixture upper row')
            W.charge(1+k,kind='actual complete expert upper');A.add(1+k);D.append((n,R));N+=n;U+=n*ticks(max(R),bits)[1]
        if not D or expected_frames is not None and len(D)!=expected_frames:raise ValueError('actual complete source upper extent')
        p=(F(1),)+(F(0),)*(k-1)
        # At any positive exact feasible reference, dot(w,grad)=N.
        def tangent(w):
            a=0;g=[0]*k
            for n,R in D:
                W.charge(k+1,kind='exact shared-rate upper tangent');z=sum((v*x for v,x in zip(w,R)),F(0))
                if z<=0:raise Refused('actual positive shared-rate reference')
                a+=n*ticks(z,bits)[1]
                for j,x in enumerate(R):g[j]+=ceil(F(n*S)*x/z)
            return a+ceil(F(3,2)*max(0,max(g)-N*S))
        try:u=tangent(p);stats['certified_tangents']=1;U=min(U,u)
        except (Refused,WorkRefused,MemoryError):return Bound(U,U-fee_floor,p,dict(stats,route='per-event oracle fallback'))
        if U-fee_floor<=required:return Bound(U,U-fee_floor,p,dict(stats,route='neutral exact tangent'))
        B=Arena(L);reason=None
        try:
            import numpy as np
            B.add(len(D)*(k+3)+4*k);X=np.array([tuple(map(float,R))for n,R in D],dtype=np.float64);C=np.array([n for n,R in D],dtype=np.float64)
            if not np.isfinite(X).all()or not np.isfinite(C).all():raise Refused('actual numerical upper proposal range')
            w=np.full(k,1/k);M=max(1,1+3*N*k//16);best=w.copy();value=-float('inf');seen=set();cost=len(D)*(3*k+2)+k
            while perf_counter()<end and W.n+cost+len(D)*(k+1)<=W.cap:
                W.charge(cost,kind='numeric shared-rate proposal');z=X@w
                if np.any(z<=0)or not np.isfinite(z).all():break
                h=float(np.dot(C,np.log(z)));g=X.T@(C/z)
                if h>value:value=h;best=w.copy()
                if (float(g.max())-N)*1.5<=8.:break
                key=tuple(int(round(x*M))for x in w)
                if key in seen:break
                B.add(k+1);seen.add(key);v=w*g;v/=v.sum()
                if np.array_equal(v,w):break
                w=v;stats['numeric_iterations']+=1
            T=[ceil(M*F(float(v)))for v in best];T[0]=max(1,T[0]);q=tuple(F(v,sum(T))for v in T)
            # Exact tangent only; numerical convergence irrelevant.
            z=tangent(q);stats['certified_tangents']+=1
            if z<U:U=z;p=q
        except (Refused,WorkRefused,MemoryError,OverflowError,ValueError,FloatingPointError,ImportError)as e:reason=str(e)
        finally:B.close()
        return Bound(U,U-fee_floor,p,dict(stats,route='exact tangent + optional numeric reference',reason=reason))
    finally:A.close()
