"""Actual all-use structural cotangent for LCP operation support birth.

Reverse scalar log source score of complete correlated effect DAG.
Cotangent support includes CURRENT ZERO matrix entries where a
single changed conditional output could reach future evidence.
Compose reverse uses actual sparse joins. Arbitrary-arity effect
reverse uses one-break prefix/suffix path products (all actual
potential state IDs at the missing link), not division by old
transition probability or independent marginal inputs.

For actual reachable input tuple X of shared physical op, aggregate
S_z = derivative of log evidence wrt replacing that row by point z
(before subtracting old use), T = old selected-row-use expectation.
Collect exact input-row or actual physical default/override scopes.
S_z-T is local directional score only; higher-order synergistic
births remain possible. Forward marks/finite envelope and complete
decoded CP replay in lsp_support_birth are decision authority.
No source IO, no raw labels beyond caller bound actual Trace.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from latent_rule_provenance import Arena
from joint_latent_parse import Refused,Arithmetic
from latent_stack_language import Tickets
import latent_stack_effect_circuit as FX
from lsp_support_birth import flat,unflat,Edit,reachable,cache_check,_rational
from bayesian_marked_forest import guard

class Base:
    """Actual full cached numeric values, or exact on-demand
    last-use recomputation of requested child subgraphs. Resource
    route chosen from actual conservative dense named extent."""
    def __init__(self,T,M,A,cache=None,route="auto"):
        T.check(M);cache_check(cache,T,M,A)
        if route not in("auto","cache","recompute"):raise ValueError("actual base message supply route")
        self.T=T;self.M=M;self.A=A;self.C=cache;self.owned=False;self.visits=0
        if cache is None and(route=="cache"or route=="auto"and T.quote()["dense"]<=A.L.cells-A.L.live):
            try:self.C=FX.Cache(T,M,A);self.owned=True
            except (Refused,MemoryError):
                if route=="cache":raise
                self.C=None # exact subgraph recomputation fallback
    def close(self):
        if self.owned:self.C.close()
        self.C=None;self.owned=False
    def get(self,ids,holder):
        J0=set(ids);L=self.A.L
        if self.C is not None:return {i:self.C.D[i]for i in J0}
        H=Arena(L);D={};U=Counter();J=set(J0);Q=list(J0)
        try:
            H.add(2*len(J))
            for i in J0:U[i]+=1
            while Q:
                i=Q.pop();L.charge()
                for j in self.T.nodes[i].children:
                    if j not in U:H.add(2)
                    U[j]+=1
                    if j not in J:H.add(2);J.add(j);Q.append(j)
            H.add(len(J))
            for i in sorted(J):
                A0=Arena(L)
                try:
                    X=FX.value(self.T,self.M,i,D,self.A,A0);self.visits+=1
                    if U[i]:H.add(FX.cells(X));D[i]=X
                    for j in self.T.nodes[i].children:
                        U[j]-=1
                        if not U[j]:H.drop(FX.cells(D.pop(j)))
                finally:A0.close()
            V={i:D[i]for i in J0};holder.add(sum(FX.cells(X)for X in V.values()));return V
        finally:H.close()

class Adj:
    def __init__(self,shape,A):
        self.shape=shape;self.A=A;self.H=Arena(A.L);self.rows={};self.closed=False
    def close(self):
        if not self.closed:self.closed=True;self.H.close();self.rows.clear()
    def add(self,i,j,p):
        if not p[1]:return
        if self.closed or not 0<=i<self.shape[0]or not 0<=j<self.shape[1]:raise ValueError("actual structural adjoint entry")
        R=self.rows.get(i)
        if R is None:self.H.add(1);R={};self.rows[i]=R
        if j in R:R[j]=self.A.add(R[j],p)
        else:self.H.add(3);R[j]=p
    def bycol(self,H):
        D={}
        for i,row in self.rows.items():
            for j,p in row.items():
                if j not in D:H.add(1);D[j]=[]
                H.add(2);D[j].append((i,p))
        return D

class Evidence:
    def __init__(self,M,T,A,scope):
        self.M=M;self.trace=T;self.source=T.source_token;self.A=A;self.L=A.L;self.scope=scope;self.H=Arena(A.L);self.rows={};self.closed=False;self.complete=False;self.path_visits=self.break_visits=0;self.receipt=None
        self.contract=(M.structural(),M.prior,M.heads,M.ops);self.offered_ops=frozenset();self.support_only=bool(getattr(A,"support_only",False))
    def close(self):
        if not self.closed:self.closed=True;self.H.close();self.rows.clear()
    def row(self,key):
        D=self.rows.get(key)
        if D is None:self.H.add(5);D=[self.A.zero,{}];self.rows[key]=D
        return D
    def add(self,key,t,mass,g):
        D=self.row(key);A=self.A;D[0]=A.add(D[0],t)
        for z,p in g.items():
            q=A.mul(mass,p)
            if not q[1]:continue
            if z in D[1]:D[1][z]=A.add(D[1][z],q)
            else:self.H.add(3);D[1][z]=q
    def check(self,M):
        if self.closed or not self.complete or M is not self.M or self.contract!=(M.structural(),M.prior,M.heads,M.ops):raise ValueError("actual complete same anchor evidence")
    def offers(self,M,*,absent_only=True):
        """Actual data-native row/destination proposals and directed
        local score. No physical tariff or global source exclusion."""
        self.check(M)
        if self.support_only:raise ValueError("Boolean support is reachability only, not directional numeric score")
        L=self.L;A=Arithmetic(L)
        for (i,kind,j),(T,R) in self.rows.items():
            o=M.ops[i]
            if kind=="physical":q=o.default if j==-1 else dict(o.rows)[j];old={z for z,p in q.terms}
            else:
                X=unflat(M,o,j);old={z for z,p in o.evaluator(M.types,A)(X)}
            t0,t1=map(lambda x:_rational(x,L),T)
            for z,S in R.items():
                if (absent_only or len(old)==1)and z in old:continue
                s0,s1=map(lambda x:_rational(x,L),S)
                a,b=s0-t1,s1-t0;guard(L,a,b);L.charge()
                yield Edit(i,kind,j,Tickets(((z,1),))),(a,b),z not in old
    def geometry(self):
        if self.closed or not self.complete:raise ValueError("actual complete source cotangent")
        return dict(rows=len(self.rows),row_outputs=sum(len(r[1])for r in self.rows.values()),paths=self.path_visits,one_break_paths=self.break_visits,receipt=self.receipt,named=self.L.receipt())

def paths(links,start,A):
    """Actual sparse complete path product, iterative arbitrary arity."""
    if not links:yield (start,),A.one;return
    X=[start];Q=[iter(links[0][start])];W=[A.one]
    while Q:
        j=len(Q)-1;A.L.charge()
        try:v,p=next(Q[-1])
        except StopIteration:
            Q.pop()
            if len(X)>1:X.pop();W.pop()
            continue
        z=A.mul(W[-1],p)
        if j+1==len(links):
            if z[1]:yield tuple(X)+(v,),z
        elif z[1]:
            X.append(v);W.append(z);Q.append(iter(links[j+1][v]))

def terminal(g,row,A):
    return A.sum(A.mul(p,g[z])for z,p in row if z in g)

def effect_exposure(E,M,i,links,G):
    A=E.A;o=M.ops[i];R=o.evaluator(M.types,A);D=frozenset(j for j,p in o.rows)
    for x,g in G.rows.items():
        for X,p in paths(links,x,A):
            E.path_visits+=1;A.L.charge();j=flat(M,o,X);t=A.mul(p,terminal(g,R(X),A))
            if E.scope in("input","both")or E.scope=="auto"and o.default is None:E.add((i,"input",j),t,p,g)
            if o.default is not None and E.scope in("physical","both","auto"):E.add((i,"physical",j if j in D else -1),t,p,g)

def effect_reverse(E,M,i,links,G,k,H):
    """Derivative w.r.t. one internal link, including absent entries.
    Prefix/suffix current support joined across every actual potential
    break state. Other links fixed, no full hidden lower-stack worlds."""
    A=E.A;L=A.L;o=M.ops[i];R=o.evaluator(M.types,A);n=M.types[o.inputs[k+1]].dim
    for x,g in G.rows.items():
        for P,p in paths(links[:k],x,A):
            a=P[-1]
            for b in range(n):
                L.charge()
                for Q,q in paths(links[k+1:],b,A):
                    E.break_visits+=1;L.charge();z=terminal(g,R(P+Q),A)
                    if z[1]:H.add(a,b,A.mul(A.mul(p,q),z))

def compose_reverse(G,X,Y,H0,H1,A):
    if H0 is not None:
        R=Arena(A.L)
        try:
            C=G.bycol(R)
            for k,row in enumerate(Y):
                for j,p in row:
                    for i,g in C.get(j,()):H0.add(i,k,A.mul(g,p))
        finally:R.close()
    if H1 is not None:
        for i,row in enumerate(X):
            g=G.rows.get(i)
            if not g:continue
            for k,p in row:
                for j,q in g.items():H1.add(k,j,A.mul(p,q))

def expose(T,M,A,*,ops=None,scope="auto",cache=None,route="auto",owner_certified=False,support_only=False):
    """Complete actual whole-source log-gradient exposure over offered
    physical op IDs. Refusal is explicit; candidate-specific positive
    forward mark route is independent fallback, not partial result
    exclusion. No new old model query or public schedule reconstruction."""
    if owner_certified is not True or not isinstance(A,Arithmetic)or type(support_only)is not bool or support_only!=bool(getattr(A,"support_only",False))or M.mode or scope not in("auto","physical","input","both"):raise ValueError("actual full source exposure owner")
    K=tuple(range(len(M.ops)))if ops is None else tuple(ops)
    if not K or len(set(K))!=len(K)or any(type(i)is not int or not 0<=i<len(M.ops)for i in K):raise ValueError("actual offered physical operation IDs")
    if scope=="physical"and any(M.ops[i].default is None for i in K):raise ValueError("coordinate op has no physical probability row; use input scope")
    K=frozenset(K);mask=sum(1<<(1+len(M.types)+i)for i in K);L=A.L;B=Base(T,M,A,cache,route);E=None;G={};H=Arena(L)
    def adj(i):
        q=G.get(i)
        if q is None:q=Adj(T.nodes[i].shape,A);G[i]=q;H.add(1)
        return q
    try:
        E=Evidence(M,T,A,scope);E.offered_ops=K;J,U=reachable(T,L,H)
        for i,c in T.roots.items():
            if not T.nodes[i].deps&mask:continue
            R=Arena(L)
            try:
                X=B.get((i,),R)[i];z=A.sum(p for j,p in X[0])
                if z[0]<=0:raise Refused("actual positive anchor segment unresolved")
                q=A.div(A.number(c),z);g=adj(i)
                # Includes all possible root output states, even zero
                # current mass, since derivative of row sum is one.
                for j in range(T.nodes[i].shape[1]):g.add(0,j,q)
            finally:R.close()
        for i in reversed(J):
            g=G.pop(i,None)
            if g is None:continue
            H.drop(1);n=T.nodes[i];R=Arena(L)
            try:
                if n.kind==2:
                    u,v=n.children;x=B.get((u,v),R)
                    p=adj(u)if T.nodes[u].deps&mask else None;q=adj(v)if T.nodes[v].deps&mask else None
                    compose_reverse(g,x[u],x[v],p,q,A)
                elif n.kind==3:
                    j=n.args[0];x=B.get(n.children,R);links=tuple(x[k]for k in n.children)
                    if j in K:effect_exposure(E,M,j,links,g)
                    for k,u in enumerate(n.children):
                        if T.nodes[u].deps&mask:effect_reverse(E,M,j,links,g,k,adj(u))
                elif n.kind not in(0,1):raise ValueError("actual decoded source effect node")
            finally:g.close();R.close()
        if G:raise ArithmeticError("actual topological cotangent extent")
        E.complete=True;E.receipt=dict(base_route="cache"if B.C is not None else"recompute",base_recomputed_nodes=B.visits,source_nodes=len(J))
        return E
    except BaseException:
        if E is not None:E.close()
        raise
    finally:
        for g in G.values():g.close()
        H.close();B.close()
