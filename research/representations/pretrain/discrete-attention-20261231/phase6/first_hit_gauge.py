"""Compare gain orbit first-hit support with literal reachable lifted graph, including loops/parallel edges."""
from random import Random
def compose(a,b):return tuple(a[b[i]] for i in range(len(b)))
def inv(a):
    z=[None]*len(a)
    for i,x in enumerate(a):z[x]=i
    return tuple(z)
def graph(n,es):
    a=[[] for _ in range(n)]
    for u,v,p in es:a[u].append((v,p));a[v].append((u,inv(p)))
    return a
def gauge(g,s,t,z,K):
    if s==t:return {z}
    P={s:tuple(range(K))};q=[s]
    for u in q:
        for v,p in g[u]:
            if v!=t and v not in P:P[v]=compose(p,P[u]);q.append(v)
    Pinv={u:inv(p) for u,p in P.items()};H=[]
    for u in q:
        for v,p in g[u]:
            if v!=t:H.append(compose(Pinv[v],compose(p,P[u])))
    Q=[z];O={z}
    for x in Q:
        for a in H:
            y=a[x]
            if y not in O:O.add(y);Q.append(y)
    return {p[P[u][x]] for u in q for v,p in g[u] if v==t for x in O}
def direct(g,s,t,z):
    q=[(s,z)];seen=set(q);Y=set()
    for u,x in q:
        if u==t:Y.add(x);continue
        for v,p in g[u]:
            y=(v,p[x])
            if y not in seen:seen.add(y);q.append(y)
    return Y
def test():
    rng=Random(8821);checks=0
    for K in range(1,7):
        for n in range(1,8):
            for _ in range(28):
                es=[]
                for j in range(rng.randrange(n*n+1)):
                    u=rng.randrange(n);v=rng.randrange(n);p=list(range(K));rng.shuffle(p);es.append((u,v,tuple(p)))
                g=graph(n,es)
                for s in range(n):
                    for t in range(n):
                        for z in range(K):
                            assert gauge(g,s,t,z,K)==direct(g,s,t,z);checks+=1
    print({"exact_first_hit_support_checks":checks})
if __name__=="__main__":test()

