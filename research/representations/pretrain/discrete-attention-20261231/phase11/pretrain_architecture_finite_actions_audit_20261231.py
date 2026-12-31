"""Grammar-independent operational audit: exact reachable predictive quotient and unbounded-suffix witness, no claim of natural semantics."""
from collections import deque,defaultdict
import numpy as np
def closure(F,E,raw,width=4096):
 m=len(E);parent={0:None};queue=deque([0])
 while queue:
    s=queue.popleft()
    for x,t in enumerate(F[:,s]):
        t=int(t)
        if t not in parent:parent[t]=(s,x);queue.append(t)
 reach=sorted(parent);classes={t:0 for t in reach}
 while True:
    sig={t:(E[t].tobytes(),tuple(classes[int(j)] for j in F[:,t])) for t in reach};code={}
    new={s:code.setdefault(sig[s],len(code)) for s in reach}
    if new==classes:break
    classes=new
 obs=np.zeros((m,256),int);s=0
 for t,x in enumerate(raw):
    if t%width==0:s=0
    obs[s,x]+=1;s=int(F[x,s])
 def path(q):
    z=[]
    while parent[q] is not None:q,x=parent[q];z.append(x)
    return bytes(reversed(z))
 def search(restrict):
    pairs=[(u,v) for i,u in enumerate(reach) for v in reach[i+1:] if classes[u]!=classes[v]]
    adj={};edges=0
    for u,v in pairs:
        z={}
        for x in range(256):
            a,b=sorted([int(F[x,u]),int(F[x,v])])
            if a==b or classes[a]==classes[b] or (restrict and (not obs[u,x] or not obs[v,x])):continue
            z.setdefault((a,b),x)
        adj[u,v]=z;edges+=len(z)
    # Iterative DFS with explicit parent links; a gray back-edge yields repeatable pair cycle.
    color={};pred={};witness=None
    for source in pairs:
        if color.get(source,0):continue
        color[source]=1;stack=[(source,iter(adj[source].items()))]
        while stack:
            node,it=stack[-1]
            try:to,x=next(it)
            except StopIteration:color[node]=2;stack.pop();continue
            if not color.get(to):
                color[to]=1;pred[to]=node,x;stack.append((to,iter(adj[to].items())))
            elif color[to]==1:
                z=[x];v=node
                while v!=to:v,a=pred[v];z.append(a)
                witness=to,bytes(reversed(z));break
        if witness:break
    if not witness:return dict(pairs=len(pairs),edges=edges,cycle=False)
    (a,b),w=witness
    # Any separating suffix to distinct immediate emission rows; raw law equivalence already known distinct.
    q=deque([(a,b,b'')]);seen={(a,b)};tail=None
    while q:
        u,v,z=q.popleft()
        if not np.array_equal(E[u],E[v]):tail=z;tv=sum(abs(int(i)-int(j)) for i,j in zip(E[u],E[v]))/512;break
        for x in range(256):
            l,r=sorted([int(F[x,u]),int(F[x,v])])
            if classes[l]!=classes[r] and (l,r) not in seen:seen.add((l,r));q.append((l,r,z+bytes([x])))
    def run(s,seq):
        for x in seq:s=int(F[x,s])
        return s
    assert run(0,path(a))==a and run(0,path(b))==b and {run(a,w),run(b,w)}=={a,b} and tail is not None
    return dict(pairs=len(pairs),edges=edges,cycle=True,first_prefix=path(a).hex(),second_prefix=path(b).hex(),loop=w.hex(),separating_suffix=tail.hex(),tv=float(tv))
 maps={tuple(int(row[s]) for s in reach) for row in F}
 return dict(reachable=len(reach),predictively_distinct=len(set(classes.values())),distinct_actions=len(maps),nonreset_actions=sum(len(set(z))>1 for z in maps),all=search(False),observed_pair_arcs=search(True))
