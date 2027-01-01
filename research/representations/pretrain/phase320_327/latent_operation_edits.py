"""Learn deterministic shared operations from actual causal term use.

Physical row edit applies to EVERY occurrence of the same decoded op
and complete actual typed operand tuple. New states outside current
carrier require explicit neutral birth/compile; new code/schedule
requires actual source geometry. Native coordinate replacement is
offered in its own representation. A one-row replacement of a native
function uses exact finite table fallback (never assume a missing row
default). Source priorities are actual reachable descendant exposure
upper counts (path multiplicity conservatively saturated), NOT
likelihood estimates or exclusion. Finite offered menu and refusal
scope explicit. Joint effects learned by actual new-color replay.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import product
from math import prod
from latent_stack_language import Op,Tickets
from latent_content_terms import deterministic,check
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from prequential_group_evidence import REFUSALS


@dataclass(frozen=True)
class Offer:
    model:object
    cp:bytes
    op:int
    row:object # actual input tuple or None (native coordinate edit)
    output:object
    kind:str
    exposure:int


def _flat(X,D):
    z=0
    for x,d in zip(X,D):
        if type(x)is not int or not 0<=x<d:raise ValueError('actual finite operation operand')
        z=z*d+x
    return z


def edit_row(M,i,X,v,L,records):
    """Exact proper deterministic same-signature operation except
    selected physical row. Current code/router and all heads fixed.
    For native coordinate op, enumerate finite input function only
    within actual records; actual semantic refusal otherwise.
    """
    o=M.ops[i];D=tuple(M.types[t].dim for t in o.inputs);K=M.types[o.output].dim;X=tuple(X)
    if len(X)!=len(D)or type(v)is not int or not 0<=v<K or type(records)is not int or records<1:raise ValueError('actual deterministic row edit')
    j=_flat(X,D);r=Tickets(((v,1),));H=Arena(L)
    try:
        if o.default is not None:
            H.add(len(o.rows)+1);Q=dict(o.rows);Q[j]=r;z=Op(o.mode,o.inputs,o.output,o.default,tuple(sorted(Q.items())))
        else:
            q=1
            for d in D:
                if d>records//q:raise Refused('actual native finite row materialization cap')
                q*=d
            H.add(sum(D)+3*q);R=[];N=Counter()
            for k,A in enumerate(product(*(range(d)for d in D))):
                L.charge(1+len(A));w=v if k==j else deterministic(M,i,A);t=Tickets(((w,1),));R.append(t);N[t]+=1
            # Exact physical sparse default choice for this fully
            # materialized function, all possible used default rows.
            # Unused default can only add overrides and is dominated
            # here because a proper used default deletes exact rows.
            # For nonuniform ULEB payload, price actual candidate.
            z=None;cost=None
            for t in N:
                L.charge(q);a=Op(o.mode,o.inputs,o.output,t,tuple((k,x)for k,x in enumerate(R)if x!=t));b=a.wire()
                if cost is None or (len(b),b)<cost:z=a;cost=len(b),b
        O=list(M.ops);O[i]=z;return M.with_ops(O)
    finally:H.close()


def exposure(D):
    """Actual complete source occurrence count and descendant exposure
    upper by reverse topological term propagation. Multiple argument
    uses/polytree merges may double count paths, saturate at N; only
    priority/geometry, not a predictive score.
    """
    N=D.n;A=[0]*len(D.terms)
    for j in D.events:A[j]+=1
    for j in range(len(A)-1,-1,-1):
        t=D.terms[j];D.W.charge(1+len(t.args),kind='actual all-use deterministic descendant exposure')
        for k in t.args:A[k]=min(N,A[k]+A[j])
    return A


def offers(D,M,I,records,*,physical=None,only_rows=None,owner_certified=False):
    """Actual encountered row menu; optional new rows provided from
    a complete candidate interpretation (linked path). All output
    states admitted when actual carrier/record budget permits; if a
    wide domain exceeds cap, observed/current explicit-head states
    prioritized and remaining options explicitly deferred.
    """
    if owner_certified is not True or not D.valid or not D.sealed or D.events is None or len(I.calls)!=len(D.terms)or type(records)is not int or records<1:raise ValueError('actual complete deterministic operation use chart')
    check(D,M);H=Arena(D.L);reason=None;deferred=0;seen=set();R=[]
    try:
        H.add(len(D.terms));A=exposure(D);Q={};V=defaultdict(set)
        for j,(t,c)in enumerate(zip(D.terms,I.calls)):
            if c is None:continue
            i,X,v=c;D.W.charge(1+len(X),kind='actual used physical typed operation row')
            k=i,X
            if k not in Q:H.add(3+len(X));Q[k]=[v,0]
            elif Q[k][0]!=v:raise ValueError('actual same physical input row differing deterministic outputs')
            Q[k][1]=min(D.n,Q[k][1]+A[j]);z=V[M.ops[i].output]
            if v not in z:H.add(1);z.add(v)
        allowed=None if only_rows is None else frozenset(only_rows)
        for (i,X),(v,e)in sorted(Q.items(),key=lambda z:(-z[1][1],z[0])):
            if allowed is not None and(i,X)not in allowed:continue
            o=M.ops[i];K=M.types[o.output].dim
            if K<=records:
                W=range(K)
            else:
                W=tuple(sorted(V[o.output]|{j for j,r in M.heads[o.output].rows}));deferred+=K-len(W)
            for w in W:
                if w==v:continue
                if len(R)>=records:raise Refused('actual finite operation offer records')
                D.W.charge(1,kind='actual used deterministic output replacement')
                try:Z=edit_row(M,i,X,w,D.L,records)
                except Refused as ex:
                    deferred+=1;reason=reason or str(ex);continue
                cp=Z.wire()
                if cp in seen:continue
                H.add(1+len(cp));seen.add(cp)
                if physical is not None and len(cp)>physical:continue
                R.append(Offer(Z,cp,i,X,w,'row',e))
        # Native operator coordinate edits are compact and may cover a
        # whole function more cheaply than many sparse row overrides.
        # Actual observed/explicit head states provide literal offers
        # only when full coordinate domain cannot be admitted.
        if allowed is None:
            for i,o in enumerate(M.ops):
                if o.default is not None:continue
                E=sum(v[1]for (j,X),v in Q.items()if j==i);E=min(E,D.n)
                if not E:continue
                T=M.types[o.output];U=tuple(k for j in o.inputs for k in M.types[j].axes)
                for j,d in enumerate(T.axes):
                    if d<=records:W=range(d)
                    else:W=tuple(sorted({T.decode(v)[j]for v in V[o.output]|{a for a,r in M.heads[o.output].rows}}));deferred+=d-len(W)
                    C=tuple(2*k for k,e in enumerate(U)if e==d)+tuple(2*w+1 for w in W)
                    for c in C:
                        if c==o.coords[j]:continue
                        if len(R)>=records:raise Refused('actual finite native coordinate offer records')
                        B=list(o.coords);B[j]=c;O=list(M.ops);O[i]=Op(o.mode,o.inputs,o.output,None,(),tuple(B));Z=M.with_ops(O);cp=Z.wire();D.W.charge(1+len(U),kind='actual native coordinate replacement')
                        if cp in seen:continue
                        H.add(1+len(cp));seen.add(cp)
                        if physical is not None and len(cp)>physical:continue
                        R.append(Offer(Z,cp,i,None,(j,c),'coordinate',E))
    except REFUSALS as e:reason=reason or str(e)
    finally:H.close()
    return dict(offers=tuple(sorted(R,key=lambda x:(-x.exposure,len(x.cp),x.cp))),deferred=deferred,reason=reason,complete_offered=reason is None and not deferred,
                scope='actual encountered deterministic physical rows and native single-coordinate replacements; no joint/all-architecture exclusion')


def linked_rows(D,I0,I1,*,owner_certified=False):
    """Actual first edit reached a DIFFERENT input row downstream.
    If output remains the old state, this is an observed absorbing
    barrier: new support-row edit can propagate the earlier change.
    Return actual linked row keys (not Cartesian row pairs). Direct
    all-use candidate evaluation still necessary.
    """
    if owner_certified is not True or len(I0.calls)!=len(D.terms)or len(I1.calls)!=len(D.terms):raise ValueError('actual complete before/after source interpretations')
    H=Arena(D.L);Q={}
    try:
        for a,b in zip(I0.calls,I1.calls):
            D.W.charge(1,kind='actual reached downstream linked operation row')
            if a is None or b is None or a[:2]==b[:2]or a[2]!=b[2]:continue
            k=b[:2]
            if k not in Q:H.add(3+len(k[1]));Q[k]=0
            Q[k]+=1
        return tuple(sorted(Q,key=lambda k:(-Q[k],k)))
    finally:H.close()
