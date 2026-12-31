"""Source-only neutral reversible cover and cocycle gauge controls."""
from positional_cover_learning import *
from itertools import permutations
from random import Random
from time import perf_counter
import json,resource

def gauge_controls():
    R=Random(14);N=0;raw=0;orbit=0
    A=(0,1);base=lambda h,y:F(1,2)if y in A else F(0)
    for j in range(6):
        n=2+j%2;r=2+j%2;I=tuple(range(r));oldlib=Library(n,tuple((i+1)%n for i in range(n)),())
        P=tuple(permutations(I));phi={(s,c):R.choice(P)for s in range(n)for c in range(256)}
        gamma,C=normalize_gauge(oldlib,r,lambda s,c:phi[s,c]);assert Cocycle.read(C.wire(),oldlib)==C
        for s in range(n):
            for c in range(256):
                t=oldlib.delta(c)[s]
                for i in I:
                    assert C.delta_id(s*256+c)[gamma[s][i]]==gamma[t][phi[s,c][i]];N+=1
        S=C.reachable();X=[{k for a,k in S if a==s}for s in range(n)]
        assert all(v==X[0]for v in X);orbit+=1
        old0=Model(b'U2',2,(1,1));old=StateModel(old0,oldlib,2,((0,1,3),))
        changes=((0,n*r-1,0),(1,0,4))
        new=transport_changes(changes,gamma,r);M=CoverModel(old,C,2,1,new)
        neutral=CoverModel(old,C,3,0);assert CoverModel.read(M.wire(),old)==M
        def orig_state(h):
            s=k=0
            for c in h:k=phi[s,c][k];s=oldlib.delta(c)[s]
            return s*r+k
        class Direct:
            K=old.K;g=old.g
            def weight(self,w,i,p):
                q=orig_state(w[:i]);k=orig_state(w[:p]);t={(a,b):t for a,b,t in changes}.get((q,k),1)
                return 1+2*(old.weight(w,i,p)-1)+t
        for w in map(bytes,product(A,repeat=4)):
            assert observer_prefix(neutral,w,base,A)==observer_prefix(old,w,base,A)
            assert observer_prefix(M,w,base,A)==observer_prefix(Direct(),w,base,A)
            raw+=1
    return dict(gauge_edges=N,raw_controls=raw,uniform_orbits=orbit)

def trace_control():
    old0=Model(b'U2',2,(1,1));old=StateModel(old0,Library(2,(1,0),()),1,((1,0,2),))
    docs=(b'\0\1\0\1',b'\1\0\0',b'\1\1\0');T=Trie(docs);Q,Z,E=context_trie(T,old.library);tree={s*256+c for s,c,t in tree_contexts(old.library)}
    keys=tuple(sorted({k for a,k,b in Q.edges if k not in tree}));D=set()
    def canon(A):
        C={};return tuple(C.setdefault(v,len(C))for v in A)
    for r in (1,2):
        ops=tuple(permutations(range(r)))
        for v in product(ops,repeat=len(keys)):
            X=dict(zip(keys,v));S=[0]*T.n
            for a,k,b in Q.edges:S[b]=X.get(k,tuple(range(r)))[S[a]]
            D.add(canon(S))
    E0={canon(A.states)for A in clone_traces(T,old.library,2)}
    assert E0==D
    L=Ledger(docs,old0,lambda h,y:F(1,2)if y in(0,1)else F(0),())
    N=0;raw=0
    for A in clone_traces(T,old.library,2):
        C,S=min_cocycle(old.library,A);assert S['complete'];r=A.n
        # Independent complete contextual operation rows and default.
        P=tuple((k,v)for k,v in A.partial if k not in tree);ops=tuple(permutations(range(r)))
        V=[tuple(x for x in ops if all(x[a]==b for a,b in w))for _,w in P]
        b=min(len(make_cocycle(old.library,r,d,tuple(((k,),v)for(k,_),v in zip(P,Q))).wire())for Q in product(*V)for d in ops)
        assert len(C.wire())==b;N+=1
        Z=CoverLedger(L,T,old,A,C)
        for mode in (0,1):
            M=CoverModel(old,C,2,mode,((0,0,3),));R=Z.raw(M);E=Counter()
            for w in docs:atom(E,observer_prefix(M,w,L.base,(0,1))*2**len(w))
            assert cmp(R,E)==0 and CoverModel.read(M.wire(),old)==M;raw+=1
    return dict(clone_partitions=len(D),min_cocycle=N,raw=raw)

if __name__=='__main__':
    s=perf_counter();a=gauge_controls();b=trace_control();print(json.dumps(dict(gauge=a,trace=b,total_seconds=perf_counter()-s,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
