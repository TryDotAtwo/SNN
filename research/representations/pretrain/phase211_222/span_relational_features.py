"""Input-born dynamic source-copy atoms and ordered relation graph.
All atom values are actual repeated subspans obtained from the
lossless physical shortest-code operation; no persistent raw ID
dictionary, lexical labels, or answer-specific delimiters.
"""
from collections import defaultdict,deque,Counter
from causal_native_package import u
from causal_span_binding import encode

def occurrences(w,a):
    if not a:return ()
    A=[];p=w.find(a)
    while p>=0:A.append(p);p=w.find(a,p+1)
    return tuple(A)

def distances(A,i):
    D={i:0};Q=deque((i,))
    while Q:
        a=Q.popleft()
        for b in A[a]:
            if b not in D:D[b]=D[a]+1;Q.append(b)
    return D

def features(G,s,q):
    # Raw source prefix is actual available memory. Query atom values
    # are read only after the complete source/query input arrives.
    _,Q,_=encode(s,q);query=tuple(q[x.start:x.end]for x in Q if x.kind)
    atoms=set(query);blocks=[];p=0;D=G.source_delims
    for b,d in G.blocks(s,False):
        _,S,_=encode(s[:p],b);atoms.update(b[x.start:x.end]for x in S if x.kind);blocks.append(b);p+=len(b)
        if d:p+=len(G.tok.words[D[d-1]])
    if p!=len(s):raise ArithmeticError('actual raw source block chronology')
    A=tuple(sorted(atoms));I={x:i for i,x in enumerate(A)};E=[set()for _ in A];R=[set()for _ in A];H=[set()for _ in A]
    count=Counter();blockset=[set()for _ in A];both=Counter();ordered=Counter();joint=Counter()
    for k,b in enumerate(blocks):
        occ={i:occurrences(b,a)for i,a in enumerate(A)};occ={i:v for i,v in occ.items()if v}
        for i,v in occ.items():count[i]+=len(v);blockset[i].add(k)
        for i,V in occ.items():
            for j,W in occ.items():
                if i==j:continue
                both[i,j]+=1
                # Ordered nonoverlapping raw span pair; any actual
                # compatible occurrences establish the edge.
                z=sum(x+len(A[i])<=y for x in V for y in W)
                if z:ordered[i,j]+=z;E[i].add(j);R[j].add(i);H[i].add(j);H[j].add(i)
    out={b'\0':len(A),b'\1':sum(map(len,E)),b'\2':len(query),b'\3':len(blocks)}
    def key(op,*idx):return bytes((op,))+b''.join(u(i)for i in idx)
    cache={}
    for a,v in enumerate(query):
        i=I[v];D0=distances(E,i);D1=distances(H,i);cache[i]=(D0,D1)
        B=blockset[i];out.update({key(4,a):count[i],key(5,a):len(B),key(6,a):min(B)if B else 0,key(7,a):max(B)if B else 0,key(8,a):len(E[i]),key(9,a):len(R[i]),key(10,a):len(D0),key(11,a):len(D1)})
    for a,v in enumerate(query):
        i=I[v];D0,D1=cache[i]
        for b,w in enumerate(query):
            if a==b:continue
            j=I[w];out.update({key(12,a,b):both[i,j],key(13,a,b):ordered[i,j],key(14,a,b):int(j in D0),key(15,a,b):D0.get(j,0),key(16,a,b):int(j in D1),key(17,a,b):D1.get(j,0),key(18,a,b):len(E[i]&R[j]),key(19,a,b):len(H[i]&H[j])})
    return out,dict(atoms=len(A),edges=sum(map(len,E)),blocks=len(blocks),query_atoms=len(query))
