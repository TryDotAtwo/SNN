"""Exact finite typed retractions; no assumed full core computation.
A one-vertex fold is accepted only if every mapped relation tuple
already exists. Each strict fold lowers active vertex count, and
mutual homomorphism to its image preserves positive Boolean closure.
"""
from collections import defaultdict
def fold(C,DB,L):
    D=tuple(frozenset(x)for x in DB);removed=0;tests=0
    while True:
        V=defaultdict(set);uses=defaultdict(list)
        for p,(S,R) in enumerate(zip(C.P.sigs,D)):
            for r in R:
                for s,w in zip(S,r):V[s].add(w);uses[s,w].append((p,r))
        chosen=None
        for s,ws in sorted(V.items(),key=lambda item:(item[0].kind,item[0].tag)):
            for u in sorted(ws):
                for v in sorted(ws-{u}):
                    tests+=1;L.charge(1+len(uses[s,u]));ok=True
                    for p,r in uses[s,u]:
                        q=tuple(v if t==s and w==u else w for t,w in zip(C.P.sigs[p],r))
                        if q not in D[p]:ok=False;break
                    if ok:chosen=(s,u,v);break
                if chosen:break
            if chosen:break
        if chosen is None:return D,removed,tests
        s,u,v=chosen
        E=tuple(frozenset(tuple(v if t==s and w==u else w for t,w in zip(S,r))for r in R)for S,R in zip(C.P.sigs,D))
        assert all(x<=y for x,y in zip(E,D));D=E;removed+=1
