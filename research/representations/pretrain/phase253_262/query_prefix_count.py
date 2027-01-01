"""Exact anchored full-query prefix count, adapted from reviewed segment recipe source."""
from causal_join_emitter import factor_count
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

def pref_inverse(R,w,L):
    """Disjoint exact constraints for anchored rendered word STARTS
    WITH w. At the final unresolved variable, startswith remainder
    counts len(v)>=remaining; earlier exact slices strictly shorter.
    Repeated variable aliases share actual bound value.
    """
    if R.op is not None:raise Refused('actual noninvertible renderer needs binding replay')
    A=R.anchors;V=R.variables;N=len(w)
    def go(i,p,E):
        L.charge();a=A[i];m=min(len(a),N-p)
        if w[p:p+m]!=a[:m]:return
        if N-p<=len(a):yield E,None;return
        p+=len(a)
        if i==len(V):return
        v=V[i];r=w[p:]
        if v in E:
            b=E[v];m=min(len(b),len(r))
            if r[:m]!=b[:m]:return
            if len(r)<=len(b):yield E,None;return
            yield from go(i+1,p+len(b),E);return
        # Exactly one final partial variable possibility for an actual
        # assignment; all shorter exact slices disjoint by length.
        yield E,(v,r)
        for j in range(len(r)):
            L.charge();Q=dict(E);Q[v]=r[:j]
            yield from go(i+1,p+j,Q)
    yield from go(0,0,{})

def restricted_count(R,V,bound,partial):
    if partial is None:return R.count(V,bound)
    v,prefix=partial;L=V.L;A=Arena(L);T=[]
    try:
        for atom in R.atoms:
            Q=tuple(r for r,u in atom.columns);I=tuple(u for r,u in atom.columns);S=tuple(sorted(set(I)-set(bound)));D={}
            with V.projected(atom.route,Q)as Z:
                for row in Z:
                    E=dict(bound);ok=True;L.charge(1+len(row))
                    for u,w in zip(I,row):
                        if u==v and not w.startswith(prefix)or u in E and E[u]!=w:ok=False;break
                        E[u]=w
                    if ok:
                        k=tuple(E[u]for u in S)
                        if k not in D:A.add(1+len(k)+sum(map(len,k)));D[k]=1
            if not D:return 0
            T.append((S,D))
        return factor_count(T,L)
    finally:A.close()


