"""Exact proper fresh lexical names on countably many byte strings.

Sources: finite epsilon-free stochastic automata, positive finite-word law,
a.s. stop checked structurally. Grouped iid copies use symmetric occupancy
Hadamard product. All-different is joint condition for fixed binder counts,
not sequential size-biased sampling and not projective in total count.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter,deque
from itertools import product
from math import factorial,comb,prod
from heapq import heappush,heappop

class Limit(Exception):pass

def indices(bounds):
    return tuple(sorted(product(*(range(x+1) for x in bounds)),key=lambda a:(sum(a),a)))
def addidx(a,b):return tuple(x+y for x,y in zip(a,b))
def subidx(a,b):return tuple(x-y for x,y in zip(a,b))
def leidx(a,b):return all(x<=y for x,y in zip(a,b))
def fp(a):return prod(factorial(x) for x in a)
def poly_mul(A,B,bounds):
    C=defaultdict(F)
    for a,x in A.items():
        if not x:continue
        for b,y in B.items():
            if not y:continue
            c=addidx(a,b)
            if leidx(c,bounds):C[c]+=x*y
    return dict(C)

@dataclass(frozen=True)
class Source:
    alpha:tuple
    stop:tuple
    edges:tuple # per state tuple(byte,dst,exact weight)
    def __post_init__(self):
        n=len(self.alpha)
        if n<1 or len(self.stop)!=n or len(self.edges)!=n:raise ValueError('source shape')
        pos=lambda x:isinstance(x,F) and x>=0
        if any(not pos(x) for x in self.alpha+self.stop) or sum(self.alpha,F(0))!=1:raise ValueError('source initial')
        T=[];rev=[set() for _ in range(n)]
        for i,R in enumerate(self.edges):
            D=defaultdict(F)
            for a,j,w in R:
                if not isinstance(a,int) or not 0<=a<256 or not isinstance(j,int) or not 0<=j<n or not pos(w):raise ValueError('source edge')
                if w:D[a,j]+=w;rev[j].add(i)
            if sum(D.values(),F(0))+self.stop[i]!=1:raise ValueError('source row not normalized')
            C=defaultdict(dict)
            for (a,j),w in D.items():C[a][j]=w
            T.append(dict(C))
        reachable={i for i,a in enumerate(self.alpha) if a};q=list(reachable)
        while q:
            i=q.pop()
            for C in T[i].values():
                for j in C:
                    if j not in reachable:reachable.add(j);q.append(j)
        productive={i for i,a in enumerate(self.stop) if a};q=list(productive)
        while q:
            i=q.pop()
            for j in rev[i]:
                if j not in productive:productive.add(j);q.append(j)
        if not reachable<=productive:raise ValueError('nonproper finite stopping source')
        object.__setattr__(self,'table',tuple(T))
        object.__setattr__(self,'n',n)
        object.__setattr__(self,'reachable',frozenset(reachable))
        object.__setattr__(self,'alphabet',frozenset(a for i in reachable for a in T[i]))
    def step(self,alpha,a):
        out=defaultdict(F)
        for i,x in alpha.items():
            for j,w in self.table[i].get(a,{}).items():out[j]+=x*w
        return dict(out)
    def initial(self):return {i:x for i,x in enumerate(self.alpha) if x}
    def word(self,w):
        v=self.initial()
        for a in w:
            v=self.step(v,a)
            if not v:return F(0)
        return sum((x*self.stop[i] for i,x in v.items()),F(0))

class Observer:
    """Full transition effect on moving DFA states; absorbing states implicit.
    This observes any raw byte concatenation, overlapping lexical spellings
    allowed. Explicit finite table makes fixed-state detection exact.
    """
    def __init__(self,table,start):
        self.table=tuple(tuple(x) for x in table);self.n=len(table);self.start=start
        if not 0<=start<self.n or any(len(R)!=256 or any(not isinstance(x,int) or not 0<=x<self.n for x in R) for R in self.table):raise ValueError('DFA')
        self.moving=tuple(i for i,R in enumerate(self.table) if any(x!=i for x in R));self.pos={i:j for j,i in enumerate(self.moving)}
        self.identity=self.moving
    def step(self,i,a):return self.table[i][a]
    def next_effect(self,e,a):return tuple(self.step(i,a) for i in e)
    def effect(self,w):
        e=self.identity
        for a in w:e=self.next_effect(e,a)
        return e
    def apply(self,e,i):return e[self.pos[i]] if i in self.pos else i
    def same(self,other):return type(other) is Observer and self.start==other.start and self.table==other.table

def trivial_observer():return Observer(((0,)*256,),0)
class PrefixObserver(Observer):
    # Compact native observer: absorbing states implicit, no n×256 matrix.
    def __init__(self,w):
        self.prefix=bytes(w);L=len(self.prefix);self.n=L+258;self.start=0
        self.end=L;self.dead=L+1;self.base=L+2;self.moving=tuple(range(L+1))
        self.pos={i:i for i in self.moving};self.identity=self.moving
    def step(self,i,a):
        if i<self.end:return i+1 if a==self.prefix[i] else self.dead
        if i==self.end:return self.base+a
        return i
    def same(self,other):return isinstance(other,PrefixObserver) and self.prefix==other.prefix

def next_observer(prefix):
    """One compact DFA for STOP exactly prefix and ALL next bytes."""
    o=PrefixObserver(prefix);return o,o.end,o.dead,o.base

def add_occ(a,b):return tuple(x+y for x,y in zip(a,b))
def multinomial_occ(n,k,weights):
    """Coefficient distribution of (sum_j weights[j] X_j)^k."""
    D={(0,)*n:F(1)}
    for _ in range(k):
        E=defaultdict(F)
        for occ,v in D.items():
            for j,w in weights.items():
                x=occ[:j]+(occ[j]+1,)+occ[j+1:];E[x]+=v*w
        D=dict(E)
    return D

def initial_occ(S,k):return multinomial_occ(S.n,k,S.initial())
def occ_stop(S,o):return prod((S.stop[i]**k for i,k in enumerate(o) if k),start=F(1))
def occ_step(S,o,a):
    D={(0,)*S.n:F(1)}
    for i,k in enumerate(o):
        if not k:continue
        B=S.table[i].get(a,{})
        if not B:return {}
        G=multinomial_occ(S.n,k,B);E=defaultdict(F)
        for x,u in D.items():
            for y,v in G.items():E[add_occ(x,y)]+=u*v
        D=dict(E)
    return D

def cross(D):
    # Zero groups represented by one zero occupancy, nonzero weight1.
    for z in product(*(tuple(d.items()) for d in D)):
        yield tuple(x for x,w in z),prod((w for x,w in z),start=F(1))

def sccs(rows):
    n=len(rows);rev=[[] for _ in rows]
    for i,R in enumerate(rows):
        for j,w in R.items():
            if w:rev[j].append(i)
    seen=set();order=[]
    for root in range(n):
        if root in seen:continue
        seen.add(root);stack=[(root,iter(rows[root]))]
        while stack:
            i,I=stack[-1]
            try:j=next(I)
            except StopIteration:order.append(i);stack.pop();continue
            if j not in seen:seen.add(j);stack.append((j,iter(rows[j])))
    seen.clear();C=[]
    for root in reversed(order):
        if root in seen:continue
        seen.add(root);stack=[root];A=[]
        while stack:
            i=stack.pop();A.append(i)
            for j in rev[i]:
                if j not in seen:seen.add(j);stack.append(j)
        C.append(tuple(A))
    return tuple(C)

def gauss(A,b):
    n=len(A);R=[list(row)+[b[i]] for i,row in enumerate(A)]
    for i in range(n):
        k=next((j for j in range(i,n) if R[j][i]),None)
        if k is None:raise ArithmeticError('singular productive resolvent')
        R[k],R[i]=R[i],R[k];z=R[i][i]
        R[i]=[v/z for v in R[i]]
        for j in range(n):
            if j!=i and R[j][i]:
                z=R[j][i];R[j]=[x-z*y for x,y in zip(R[j],R[i])]
    return tuple(row[-1] for row in R)

def visits(initial,rows,stops,max_scc=None):
    """Exact initial row occupancy sum, SCC ordered. All states reachable,
    finite transient due to proper synchronized source law."""
    C=sccs(rows);where={v:i for i,G in enumerate(C) for v in G};incoming=list(initial);V=[F(0)]*len(rows)
    for g,G in enumerate(C):
        n=len(G);idx={v:i for i,v in enumerate(G)}
        if max_scc is not None and n>max_scc:raise Limit('linear solver SCC bound')
        if n==1:
            v=G[0];q=1-rows[v].get(v,F(0))
            if q<=0:raise ArithmeticError('nontransient source')
            a=(incoming[v]/q,)
        else:
            A=[[F(int(i==j)) for j in range(n)] for i in range(n)]
            for i,v in enumerate(G):
                for u,w in rows[v].items():
                    if u in idx:A[idx[u]][i]-=w
            a=gauss(A,[incoming[v] for v in G])
        for v,x in zip(G,a):
            if x<0:raise ArithmeticError('negative occupancy')
            V[v]=x
            for u,w in rows[v].items():
                if where[u]!=g:
                    if where[u]<g:raise AssertionError('SCC order')
                    incoming[u]+=x*w
    return tuple(V),max(map(len,C),default=0)

def moment(sources,a,obs,forbidden=(),max_states=None,max_arcs=None,max_scc=None):
    """All observer-color mixed moments for nonzero degree a, exact.
    Product of identical copies compressed by occupancy per declared type.
    Limits cap compiled records, not bigint/prep/time or temporary convolutions.
    """
    sources=tuple(sources);a=tuple(a)
    if len(a)!=len(sources) or not sum(a) or any(not isinstance(k,int) or k<0 for k in a):raise ValueError('degree')
    states=[];index={};queue=deque();R=[];stop=[];I=[];arcs=0;cache={}
    def intern(z):
        if z not in index:
            if max_states is not None and len(states)>=max_states:raise Limit('product state cap')
            index[z]=len(states);states.append(z);queue.append(z);R.append(None);stop.append(None);I.append(F(0))
        return index[z]
    init=[initial_occ(S,k) for S,k in zip(sources,a)]
    for occ,w in cross(init):
        if w:I[intern((occ,obs.identity))]+=w
    while queue:
        z=queue.popleft();i=index[z];occ,e=z;stop[i]=prod((occ_stop(S,o) for S,o in zip(sources,occ)),start=F(1));D=defaultdict(F)
        alphabet=None
        for S,o in zip(sources,occ):
            for j,k in enumerate(o):
                if k:
                    A=set(S.table[j])
                    alphabet=A if alphabet is None else alphabet&A
        for b in sorted(alphabet or ()):
            A=[]
            for t,(S,o) in enumerate(zip(sources,occ)):
                k=t,o,b
                if k not in cache:cache[k]=occ_step(S,o,b)
                A.append(cache[k])
            e1=obs.next_effect(e,b)
            for o,w in cross(A):
                if not w:continue
                j=intern((o,e1))
                if j not in D and max_arcs is not None and arcs+len(D)>=max_arcs:raise Limit('product arc cap')
                D[j]+=w
        R[i]=dict(D);arcs+=len(D)
        if max_arcs is not None and arcs>max_arcs:raise AssertionError('arc accounting')
        if sum(D.values(),F(0))+stop[i]>1:raise AssertionError('synchrony row')
    V,s=visits(I,R,stop,max_scc);P=defaultdict(F)
    for (_,c),v,f in zip(states,V,stop):
        if f:P[c]+=v*f
    if sum(P.values(),F(0))>1:raise ArithmeticError('moment total')
    for w in set(forbidden):
        v=prod((S.word(w)**k for S,k in zip(sources,a) if k),start=F(1))
        if v:P[obs.effect(w)]-=v
    if any(v<0 for v in P.values()):raise ArithmeticError('negative excluded moment')
    return {c:v for c,v in P.items() if v},dict(states=len(states),arcs=arcs,max_scc=s,occupancy_edge_cache=len(cache),max_visit_bits=max((max(v.numerator.bit_length(),v.denominator.bit_length()) for v in V),default=0))

def elementary(P,bounds):
    """Multivariate Newton identity from nonzero mixed power sums P[a]."""
    I=indices(bounds);zero=(0,)*len(bounds);E={zero:F(1)}
    for n in I[1:]:
        z=F(0);k=sum(n)
        for a,p in P.items():
            if leidx(a,n) and p:
                m=sum(a);z+=((-1)**(m-1))*F(factorial(m),fp(a))*p*E.get(subidx(n,a),F(0))
        z/=k
        if z<0:raise ArithmeticError('negative elementary coefficient')
        if z:E[n]=z
    return E

class Bank:
    """Moment/elementary coefficient cache for one observer and old-name set.
    Recompute tied source edits only in degrees involving changed groups;
    other exact mixed moments reusable. Bounds include declared total binder
    counts, changing m changes normalization (not projective).
    """
    def __init__(self,sources,bounds,obs,forbidden=(),limits=None,previous=None):
        self.sources=tuple(sources);self.bounds=tuple(bounds);self.obs=obs;self.forbidden=frozenset(bytes(w) for w in forbidden)
        if len(self.sources)!=len(self.bounds) or any(not isinstance(x,int) or x<0 for x in self.bounds):raise ValueError('bounds')
        self.moments={};self.stats={};self.reused=0;limits=limits or {}
        use=previous is not None and previous.obs.same(obs) and previous.forbidden==self.forbidden and len(previous.sources)==len(self.sources)
        for a in indices(self.bounds)[1:]:
            if use and a in previous.moments and all(not k or S==T for k,S,T in zip(a,self.sources,previous.sources)):
                self.moments[a]=previous.moments[a];self.stats[a]=dict(reused=True);self.reused+=1
            else:self.moments[a],self.stats[a]=moment(self.sources,a,obs,self.forbidden,**limits)
        C={c for M in self.moments.values() for c in M}
        E={}
        for c in C:
            P={a:M.get(c,F(0)) for a,M in self.moments.items()}
            E[c]=elementary(P,self.bounds)
        self.set_coefficients(E)
    def set_coefficients(self,E):
        self.E={c:dict(p) for c,p in E.items()};self.colors=tuple(sorted(self.E));self.total={(0,)*len(self.bounds):F(1)}
        for c in self.colors:self.total=poly_mul(self.total,self.E[c],self.bounds)
        self.Z=fp(self.bounds)*self.total.get(self.bounds,F(0));self.completion_cache={}
    def fixed(self,types,words):
        """Marginal probability for known labeled distinct fresh binders.
        Normalize by total m, not by independent conditioned priors."""
        if len(types)!=len(words) or len(set(words))!=len(words) or any(w in self.forbidden for w in words):return F(0)
        if not self.Z:raise ValueError('no feasible distinct allocation')
        c=Counter(types)
        if any(not 0<=t<len(self.bounds) or n>self.bounds[t] for t,n in c.items()):raise ValueError('binding types')
        remaining=tuple(k-c[t] for t,k in enumerate(self.bounds));weight=prod((self.sources[t].word(w) for t,w in zip(types,words)),start=F(1))
        if not weight:return F(0)
        P={}
        for a,M in self.moments.items():
            if leidx(a,remaining):
                p=sum(M.values(),F(0))-sum(prod((S.word(w)**k for S,k in zip(self.sources,a) if k),start=F(1)) for w in words)
                if p<0:raise ArithmeticError('negative fixed evidence moment')
                if p:P[a]=p
        e=elementary(P,remaining)
        return weight*fp(remaining)*e.get(remaining,F(0))/self.Z
    def completion(self,counts):
        """Mass of all assignments of unmentioned binder labels for a fixed
        observed color assignment to some distinct labeled slots."""
        counts=tuple(counts)
        if counts in self.completion_cache:return self.completion_cache[counts]
        d=len(self.bounds);C=len(self.colors)
        if len(counts)!=C*d or any(x<0 for x in counts):raise ValueError('color counts')
        left=tuple(self.bounds[t]-sum(counts[c*d+t] for c in range(C)) for t in range(d))
        if any(x<0 for x in left):return F(0)
        P={(0,)*d:F(1)}
        for c,col in enumerate(self.colors):
            v=counts[c*d:(c+1)*d];A={}
            for n,e in self.E[col].items():
                r=subidx(n,v)
                if any(x<0 for x in r) or not leidx(r,left):continue
                z=e*F(fp(n),fp(r))
                if z:A[r]=z
            P=poly_mul(P,A,left)
            if not P:break
        z=fp(left)*P.get(left,F(0));self.completion_cache[counts]=z;return z
