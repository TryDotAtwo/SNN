"""Exact typed relational structure isomorphism, literal-free Boolean case.
No hash or WL equivalence assumed; refinement only indexes/prunes.
Generic finite colored incidence graph, exact individualization with
explicit refusal-to-finer-class fallback. No source loader.
"""
from collections import Counter,defaultdict
from joint_latent_parse import Refused
from partial_semantic_posterior_upper import no_literals_boolean

def graph(C,DB):
    colors=[];adj=[];values={}
    def node(color):
        i=len(colors);colors.append(color);adj.append(set());return i
    def edge(a,b):adj[a].add(b);adj[b].add(a)
    for p,(S,R) in enumerate(zip(C.P.sigs,DB)):
        for r in sorted(R):
            if len(r)!=len(S):raise ValueError('actual relational tuple arity')
            f=node((1,p,len(r)))
            for j,(s,w) in enumerate(zip(S,r)):
                z=(s,w)
                if z not in values:values[z]=node((0,s.kind,s.tag))
                k=node((2,p,j));edge(f,k);edge(k,values[z])
    return tuple(colors),tuple(tuple(sorted(a))for a in adj)

def canon(rows):
    keys=sorted(set(rows));D={k:i for i,k in enumerate(keys)};return tuple(D[k]for k in rows)

def refine(A,C,L):
    while True:
        m=len(A)+sum(map(len,A));L.charge(m);L.take(4*m)
        try:X=canon(tuple((C[i],tuple(sorted(C[j]for j in row)))for i,row in enumerate(A)))
        finally:L.release(4*m)
        # Signatures preserve previous partition, count only increases.
        if len(set(X))==len(set(C)):return X
        C=X

def fingerprint(G,L):
    colors,A=G;C=refine(A,canon(colors),L)
    # Include actual original colors (not only rank numbers) and
    # stable refined classes with exact multisets of neighbor colors.
    R=Counter((colors[i],C[i],tuple(sorted(C[j]for j in row)))for i,row in enumerate(A))
    return tuple(sorted(R.items()))

def exact_iso(G,H,L):
    u,A=G;v,B=H;n=len(A)
    if n!=len(B)or Counter(u)!=Counter(v):return False
    # Combine both graphs to give refinement shared global meanings.
    D=A+tuple(tuple(j+n for j in row)for row in B)
    def go(C):
        C=refine(D,C,L);X=defaultdict(list);Y=defaultdict(list)
        for i,x in enumerate(C[:n]):X[x].append(i)
        for i,x in enumerate(C[n:]):Y[x].append(i)
        if set(X)!=set(Y)or any(len(X[x])!=len(Y[x])for x in X):return False
        if len(X)==n:
            m={I[0]:Y[x][0]for x,I in X.items()}
            return all(u[i]==v[m[i]] and {m[j]for j in A[i]}==set(B[m[i]])for i in range(n))
        x=min((c for c in X if len(X[c])>1),key=lambda c:(len(X[c]),c));i=X[x][0];fresh=max(C)+1
        for j in Y[x]:
            L.charge(n+1);L.take(4*n)
            try:
                T=list(C);T[i]=T[n+j]=fresh
                if go(tuple(T)):return True
            finally:L.release(4*n)
        return False
    return go(canon(u+v))

class IsoClasses:
    def __init__(self,L):
        self.L=L;self.bound=None;self.buckets=defaultdict(list);self.next=0;self.held=0;self.tests=0;self.fallback=0;self.merged=0
    def close(self):
        self.L.release(self.held);self.held=0;self.buckets.clear()
    def key(self,C,DB,compile_proofs=False):
        if C.L is not self.L or not no_literals_boolean(C):raise ValueError('actual typed literal-free Boolean response menu')
        if self.bound is None:self.bound=C
        elif self.bound is not C:raise ValueError("actual immutable compiler identity")
        L=self.L;G=graph(C,DB);n=len(G[0]);m=sum(map(len,G[1]));z=4*n+m
        try:
            L.take(z)
            try:
                k=fingerprint(G,L);s=self.buckets.get(k,())
                for i,H in s:
                    self.tests+=1
                    if exact_iso(G,H,L):self.merged+=1;return ('exact-iso',i)
                # Store only graph geometry and invariant; exact bytes
                # conservatively charged by node/color/adjacency rows.
                cost=z+sum(4+len(x[0][2])for x in k);L.take(cost);self.held+=cost
                i=self.next;self.next+=1;self.buckets[k].append((i,G));return ('exact-iso',i)
            finally:L.release(z)
        except (Refused,MemoryError,RecursionError):
            # A fresh unique class cannot merge non-equivalent inputs,
            # so the all-rate relaxed upper only becomes weaker.
            i=self.next;self.next+=1;self.fallback+=1;return ('exact-iso',i)
