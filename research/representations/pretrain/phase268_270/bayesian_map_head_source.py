"""Actual joint unknown map/head source score from immutable prior Panel.

Same observed raw query/answer each once, no deterministic map
chosen, no source raw IO. Actual query posterior changes with
earlier ANSWER evidence under attached joint model; query-only
Bayes control is a different proper input predictor over history.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from bayesian_map_head import State,prepare,stage_observed
from bayesian_marked_forest import Refused,pair,guard

def ticks(x,bits):
    from predictive_state_operations import ticks as t
    return t(x[0],bits)[0],t(x[1],bits)[1]
def plus(a,b):return a[0]+b[0],a[1]+b[1]

def upper(P,M,By,L,rows=False):
    """Per-frame all-map and all-head pointwise relaxation, fixed
    actual gate. Includes ANY prior over fixed maps/rows and local
    redraw. Only whole legal stopped query render carrier offered."""
    z=[]
    for f,b in zip(P.frames,By):
        h=F(0)
        for j in range(1,f.k):
            v=F(1)
            for R in f.roles:
                L.charge(1+len(R));v*=max((F(x[j],x[0])for x in R.values()),default=F(0))
            h+=v
        h=min(F(1),h);p=f.current[0];o=f.old[1];a=M.rate
        if M.head:h/=pair(b,L)[0]
        v=1-a+a*max(h/p,o/p)
        z.append(f.count*ticks((v,v),P.bits)[1])
    return tuple(z)if rows else sum(z)

@dataclass(frozen=True)
class Receipt:
    complete:bool
    done:int
    total:int
    query:tuple
    joint:tuple
    answer:tuple
    full_joint_lower:int
    full_joint_upper:int
    paid:object
    cp_bytes:int
    state_bytes:object
    state_beta:object
    full_paid_with_state:object
    named:dict
    refusal:object=None

def score(P,M,targets,By,L,reference_token,*,source_token,old_token,
          owner_certified=False,scope_for=None,incumbent_paid_lower=0,
          all_map_upper=None,upper_certified=False,route="auto",
          want_state=False,allow_envelope=False,envelope_bits=None):
    """Whole chronological source; actual raw feature chart and
    private observed answer IDs/masses supplied by owner. No labels
    used to construct prior key/provider schedule. One actual frame
    per chart row (no ambiguous compressed chronology).
    """
    if not owner_certified or not P.sealed or source_token!=P.source_token or old_token!=P.old_token or P.P.base!=M.P.base or P.P.features!=M.P.features or P.P.bank.wire()!=M.bank.wire()or P.P.G.wire()!=M.G.wire():
        raise ValueError("actual complete same raw-feature prior source/model chart")
    Y=tuple(targets);B=tuple(By);N=len(P.frames)
    if len(Y)!=N or len(B)!=N or any(f.count!=1 for f in P.frames)or M.local and scope_for is None:
        raise ValueError("actual chronological source and independent local scopes")
    Urows=upper(P,M,B,L,rows=True);U=sum(Urows);remU=U
    low_tick=ticks((1-M.rate,1-M.rate),P.bits)[0];remL=N*low_tick
    if all_map_upper is not None:
        if not upper_certified or type(all_map_upper)is not int:raise ValueError("actual same offered family all-map upper")
        U=min(U,all_map_upper)
    S0=1<<P.bits;fee=8*(len(M.wire())-len(M.base))*S0
    if U-fee<=incumbent_paid_lower:
        return Receipt(False,0,N,(0,0),(0,0),(0,0),remL,U,None,len(M.wire()),None,None,None,L.receipt(),"certified whole offered map/head paid upper cannot beat incumbent"),None,None
    S=None;done=0;q0=j0=a0=(0,0);state=beta=None;refusal=None
    from predictive_state_operations import Refused as WorkRefused
    try:
        S=State(M,L,reference_token)
        for i,(f,y,b)in enumerate(zip(P.frames,Y,B)):
            L.charge();scope=None if scope_for is None else scope_for(f)
            if route=="local-blocks":
                if not M.local:raise ValueError("local exchangeability route requires actual independent frame redraw")
                from jbm_local_blocks import prepare as local_prepare
                X=local_prepare(S,f,scope,owner_certified=True)
            else:X=prepare(S,f,scope,owner_certified=True,route=route)
            Q,T,A=stage_observed(X,y,b)
            v=ticks(Q,P.bits);w=ticks(T.probability,P.bits);r=ticks(A,P.bits)
            S.B.commit(T);q0=plus(q0,v);j0=plus(j0,w);a0=plus(a0,r);done+=1
            remU-=Urows[i];remL-=low_tick
            if done<N and min(U,j0[1]+remU)-fee<=incumbent_paid_lower:
                refusal="certified prefix plus remaining whole-source upper cannot beat incumbent";break
        if want_state and done==N:
            try:state=S.wire_state();beta=F(1)
            except Refused:
                if not allow_envelope:refusal="source complete, exact state unresolved"
                else:
                    from segment_latent_state import upper_state
                    E=upper_state(S.B,envelope_bits);state=E.wire();beta=E.beta
    except (Refused,WorkRefused,MemoryError)as e:refusal=str(e)
    complete=done==N;U=min(U,j0[1]+remU);Lo=j0[0]+remL
    if complete:
        U=min(U,j0[1]);j0=j0[0],U
        if j0[0]>U:raise ArithmeticError("actual same-map-family all-map upper contradicted")
    paid=tuple(x-fee for x in j0)if complete else None
    st=None if state is None else len(state)
    extra=None if st is None or paid is None else tuple(x-8*st*S0 for x in paid)
    return Receipt(complete,done,N,q0,j0,a0,Lo,U,paid,len(M.wire()),st,beta,extra,L.receipt(),refusal),S,state

def map_prior_ticks(M,assignments,L,bits):
    """Exact collapsed prior log mass of one actual fixed map z* over
    DISTINCT raw keys, not repeated uses. Hierarchical KT per actual
    decoded feature bucket, ordered assignment likelihood (no
    multinomial count factor). A deterministic point with likelihood
    L* yields Bayes lower≥prior(z*) L*/head-KT-regret. The point
    assignment is an owner source candidate, not latent truth."""
    if M.local:raise ValueError("fixed global map prior lower only; local needs scope-qualified actual distinct draws")
    P=tuple(assignments)
    if len({c for c,j in P})!=len(P):raise ValueError("actual distinct physical raw key map")
    H=defaultdict(dict);N=defaultdict(int);z=(0,0)
    for c,j in sorted(P):
        if type(j)is not int or not 0<=j<M.K:raise ValueError("actual same anonymous class carrier")
        L.charge();b=M.bucket(c,L)
        if b is None:p=F(1,M.K)
        else:
            p=F(2*H[b].get(j,0)+1,2*N[b]+M.K)
            H[b][j]=H[b].get(j,0)+1;N[b]+=1
        z=plus(z,ticks((p,p),bits))
    return z

def single_move_bounds(K,source_count,dest_count):
    """Pointwise collapsed symmetric KT prior density-ratio bounds
    when one physical key moves from its old bucket (includes key)
    into a different bucket (excludes key), SAME likelihood.
    No posterior values needed; feature-code decision preflight."""
    if type(K)is not int or K<1 or type(source_count)is not int or source_count<1 or type(dest_count)is not int or dest_count<0:
        raise ValueError("actual prior bucket geometry")
    n=source_count-1;m=dest_count
    return (F(2*n+K,(2*m+K)*(2*n+1)),
            F((2*m+1)*(2*n+K),2*m+K))
