"""Universal finite-permutation operation identifiability from composite words.

Proof-carrying Stallings folding. Signed integers +/-1..r name atomic
operations. A word runs left to right. Member queries return a compact DAG
expression in observed composite maps and their inverses; nonmembers return
two finite permutation worlds agreeing on every observed map.
No data and no assumption that arbitrary noninvertible operations are group-like.
"""
from collections import deque
from itertools import permutations
from random import Random

def inv(p):
    q=[0]*len(p)
    for i,j in enumerate(p):q[j]=i
    return tuple(q)
def then(p,q):return tuple(q[j] for j in p)
def reduce_word(w):
    z=[]
    for x in w:
        if z and z[-1]==-x:z.pop()
        else:z.append(x)
    return tuple(z)
def word_map(P,w):
    z=tuple(range(len(P[0])))
    for l in w:
        q=P[abs(l)-1]
        z=then(z,q if l>0 else inv(q))
    return z

class Expr:
    """Handle 0 identity, signed nonzero handles (negative = inverse).
    Initial 1..m are observed maps; later nodes concatenate prior handles.
    """
    def __init__(self,m):self.m=m;self.nodes=[None]*(m+1)
    def cat(self,*v):
        z=reduce_word(x for x in v if x)
        if not z:return 0
        if len(z)==1:return z[0]
        self.nodes.append(z);return len(self.nodes)-1
    def evaluate(self,h,observed,degree=None):
        O=tuple(tuple(x) for x in observed)
        if len(O)!=self.m:raise ValueError("observed count")
        d=len(O[0]) if O else degree
        if d is None or d<1 or any(len(x)!=d or set(x)!=set(range(d)) for x in O):raise ValueError("permutation ABI")
        P=[tuple(range(d))]+list(O)
        for v in self.nodes[self.m+1:]:
            z=P[0]
            for l in v:z=then(z,P[l] if l>0 else inv(P[-l]))
            P.append(z)
        return P[h] if h>=0 else inv(P[-h])

class Folded:
    """Finite original bouquet, DSU classes, zero-label path certificates.
    All certificate expressions are DAGs over original observed words.
    """
    def __init__(self,r,W):
        if type(r)!=int or r<=0:raise ValueError("positive rank")
        self.r=r;self.W=tuple(tuple(w) for w in W);self.E=Expr(len(self.W))
        if any(type(x)!=int or not 1<=abs(x)<=r for w in self.W for x in w):raise ValueError("word alphabet")
        self.edges=[];n=1
        for k,w in enumerate(self.W,1):
            a=0
            for i,l in enumerate(w):
                b=0 if i==len(w)-1 else n
                if b:n+=1
                h=k if i==len(w)-1 else 0
                self.edges.extend(((a,l,b,h),(b,-l,a,-h)));a=b
        self.parent=list(range(n));self.rank=[0]*n;self.cert=[[] for _ in range(n)];self.unions=0
        while True:
            D={};merged=False
            for e in self.edges:
                a,l,b,h=e;k=self.find(a),l
                if k not in D:D[k]=e;continue
                c,_,d,g=D[k]
                if self.find(b)==self.find(d):continue
                # Orient certificate b -> d via reverse(e), old zero
                # path a -> c, then prior edge from c to d. The atomic
                # label freely reduces to identity.
                z=self.E.cat(-h,self.connection(a,c),g)
                self.cert[b].append((d,z));self.cert[d].append((b,-z))
                self.union(b,d);merged=True;break
            if not merged:break
        self.fold=D
        self.vertices=tuple(sorted({self.find(i) for i in range(n)}))
    def find(self,a):
        while self.parent[a]!=a:
            self.parent[a]=self.parent[self.parent[a]];a=self.parent[a]
        return a
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:raise ArithmeticError("not a merge")
        if self.rank[a]<self.rank[b]:a,b=b,a
        self.parent[b]=a
        if self.rank[a]==self.rank[b]:self.rank[a]+=1
        self.unions+=1
    def connection(self,a,b):
        if self.find(a)!=self.find(b):raise ArithmeticError("not same class")
        if a==b:return 0
        Q=deque([a]);prev={a:None}
        while Q and b not in prev:
            c=Q.popleft()
            for d,h in self.cert[c]:
                if d not in prev:prev[d]=(c,h);Q.append(d)
        if b not in prev:raise ArithmeticError("missing certificate")
        z=[]
        while b!=a:
            b,h=prev[b];z.append(h)
        return self.E.cat(*reversed(z))
    def query(self,q):
        q=tuple(q)
        if any(type(x)!=int or not 1<=abs(x)<=self.r for x in q):raise ValueError("query alphabet")
        q=reduce_word(q);a=0;z=[]
        for l in q:
            e=self.fold.get((self.find(a),l))
            if e is None:return {"member":False,"counterworlds":self.countermodel(q)}
            c,_,b,h=e;z.extend((self.connection(a,c),h));a=b
        if self.find(a)!=self.find(0):return {"member":False,"counterworlds":self.countermodel(q)}
        z.append(self.connection(a,0));h=self.E.cat(*z)
        return {"member":True,"expression":h,"expression_nodes":len(self.E.nodes)-1}
    def countermodel(self,q):
        ix={u:i for i,u in enumerate(self.vertices)};n=len(ix);o=ix[self.find(0)]
        P=[{} for _ in range(self.r)]
        for a,l,b,h in self.fold.values():
            if l>0:P[l-1][ix[self.find(a)]]=ix[self.find(b)]
        a=o
        for l in q:
            M=P[abs(l)-1]
            if l>0:
                b=M.get(a)
            else:
                b=next((v for v,w in M.items() if w==a),None)
            if b is None:
                b=n;n+=1
                if l>0:M[a]=b
                else:M[b]=a
            a=b
        if a==o:raise ArithmeticError("countermodel requires nonmembership")
        Z=[]
        for M in P:
            missing=sorted(set(range(n))-set(M));unused=sorted(set(range(n))-set(M.values()))
            if len(missing)!=len(unused):raise ArithmeticError("not partial bijection")
            M.update(zip(missing,unused));Z.append(tuple(M[i] for i in range(n))+(n,))
        Z=tuple(Z)
        s=list(range(n+1));s[o],s[n]=s[n],s[o];s=tuple(s)
        Y=tuple(then(then(s,p),s) for p in Z)
        if not all(word_map(Z,w)==word_map(Y,w) for w in self.W) or word_map(Z,q)==word_map(Y,q):raise ArithmeticError("countermodel verification")
        return Z,Y
    @property
    def generates(self):
        return all((self.find(0),l) in self.fold and self.find(self.fold[self.find(0),l][2])==self.find(0) for l in range(1,self.r+1))

def controls():
    rng=Random(177);member=negative=checks=0;max_vertices=0;max_expr=0
    menus=[(2,((1,2),(1,1,2))),(2,((1,2),)),(3,()),(1,((1,1),(1,1,1)))]
    for _ in range(180):
        r=rng.randrange(1,4);A=tuple(range(1,r+1))+tuple(range(-r,0))
        W=tuple(tuple(rng.choice(A) for _ in range(rng.randrange(0,7))) for k in range(rng.randrange(0,6)))
        menus.append((r,W))
    for r,W in menus:
        G=Folded(r,W);A=tuple(range(1,r+1))+tuple(range(-r,0))
        queries=tuple((i,) for i in range(1,r+1))+W+tuple(tuple(rng.choice(A) for _ in range(rng.randrange(0,7))) for j in range(10))
        # Independent direct permutation tests of positive certificates
        # and explicit finite witnesses for every negative certificate.
        for q in queries:
            z=G.query(q)
            if z["member"]:
                member+=1
                for degree in (2,3,5):
                    P=tuple(tuple(rng.sample(range(degree),degree)) for _ in range(r));O=tuple(word_map(P,w) for w in W)
                    if G.E.evaluate(z["expression"],O,degree)!=word_map(P,q):raise AssertionError("member expression")
                    checks+=1
                max_expr=max(max_expr,z["expression_nodes"])
            else:
                negative+=1;p,t=z["counterworlds"];degree=len(p[0]);max_vertices=max(max_vertices,degree)
                if degree>2+sum(map(len,W))+len(q):raise AssertionError("finite witness bound")
                if any(set(v)!=set(range(degree)) for v in p+t):raise AssertionError("permutation")
                if not all(word_map(p,w)==word_map(t,w) for w in W) or word_map(p,q)==word_map(t,q):raise AssertionError("negative witness")
                checks+=1
        if G.generates!=all(G.query((i,))["member"] for i in range(1,r+1)):raise AssertionError("generation")
    return dict(menus=len(menus),member_queries=member,nonmember_queries=negative,exact_checks=checks,max_countermodel_degree=max_vertices,max_expression_nodes=max_expr)

if __name__=="__main__":
    import json
    print(json.dumps(controls(),sort_keys=True))
