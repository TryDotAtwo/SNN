"""Exact first-bind lexical decoder for fixed total weighted distinct names.

Precompile unobserved synchronized symmetric-power sources and suffix
potentials once; all subsequent raw name prefix/STOP/next-byte queries use
the same graph. Condition complete names, never renormalize a sequential
size-biased without-replacement rule. Prior is joint conditional iid law.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from math import factorial,prod,lcm
from collections import defaultdict,deque
from time import perf_counter
from copy import copy
import pretrain_native_fresh_lexical_20261231 as L

def suffix(rows,stop,max_scc=None):
    C=L.sccs(rows);where={v:i for i,G in enumerate(C) for v in G};H=[F(0)]*len(rows)
    for g in range(len(C)-1,-1,-1):
        G=C[g];n=len(G);idx={v:i for i,v in enumerate(G)}
        if max_scc is not None and n>max_scc:raise L.Limit('suffix SCC cap')
        rhs=[]
        for v in G:
            z=stop[v]
            for j,w in rows[v].items():
                if where[j]!=g:
                    if where[j]<g:raise AssertionError('SCC order')
                    z+=w*H[j]
            rhs.append(z)
        if n==1:
            v=G[0];z=1-rows[v].get(v,F(0))
            if z<=0:raise ArithmeticError('nontransient')
            b=(rhs[0]/z,)
        else:
            A=[[F(int(i==j)) for j in range(n)] for i in range(n)]
            for i,v in enumerate(G):
                for j,w in rows[v].items():
                    if j in idx:A[i][idx[j]]-=w
            b=L.gauss(A,rhs)
        for v,x in zip(G,b):
            if not 0<=x<=1:raise ArithmeticError('invalid suffix probability')
            H[v]=x
    return tuple(H),max(map(len,C),default=0)

class Power:
    """Mixed moment distribution over one raw lexical word, without
    observer monoid. Symmetric occupancy per source group; labeled
    transitions and exact suffix mass for all future prefix queries.
    """
    def __init__(self,sources,degree,max_states=None,max_arcs=None,max_scc=None):
        self.sources=tuple(sources);self.degree=tuple(degree)
        if len(self.sources)!=len(self.degree) or not sum(self.degree) or any(not isinstance(k,int) or k<0 for k in self.degree):raise ValueError('degree')
        Q=[];idx={};todo=deque();R=[];F0=[];I=[];cache={};arcs=0
        def intern(z):
            if z not in idx:
                if max_states is not None and len(Q)>=max_states:raise L.Limit('power state cap')
                idx[z]=len(Q);Q.append(z);todo.append(z);R.append(None);F0.append(None);I.append(F(0))
            return idx[z]
        for o,w in L.cross([L.initial_occ(S,k) for S,k in zip(self.sources,self.degree)]):
            if w:I[intern(o)]+=w
        while todo:
            o=todo.popleft();i=idx[o]
            F0[i]=prod((L.occ_stop(S,x) for S,x in zip(self.sources,o)),start=F(1))
            alphabet=None
            for S,x in zip(self.sources,o):
                for j,k in enumerate(x):
                    if k:
                        A=set(S.table[j]);alphabet=A if alphabet is None else alphabet&A
            D={}
            for b in sorted(alphabet or ()):
                A=[]
                for t,(S,x) in enumerate(zip(self.sources,o)):
                    k=t,x,b
                    if k not in cache:cache[k]=L.occ_step(S,x,b)
                    A.append(cache[k])
                E=defaultdict(F)
                for y,w in L.cross(A):
                    if not w:continue
                    j=intern(y)
                    if j not in E:
                        if max_arcs is not None and arcs>=max_arcs:raise L.Limit('power labeled arc cap')
                        arcs+=1
                    E[j]+=w
                if E:D[b]=dict(E)
            R[i]=D
            if sum((w for T in D.values() for w in T.values()),F(0))+F0[i]>1:raise AssertionError('synchrony row')
        row=[]
        for D in R:
            A=defaultdict(F)
            for T in D.values():
                for j,w in T.items():A[j]+=w
            row.append(dict(A))
        H,k=suffix(row,F0,max_scc)
        self.initial={i:x for i,x in enumerate(I) if x};self.rows=tuple(R);self.stop=tuple(F0);self.H=H
        self.total=sum((x*H[i] for i,x in self.initial.items()),F(0))
        self.last=b'';self.at=dict(self.initial);self.prefix_steps=0
        self.stats=dict(states=len(Q),labeled_arcs=arcs,max_scc=k,occupancy_cache=len(cache))
    def step(self,V,b):
        N=defaultdict(F)
        for i,x in V.items():
            for j,w in self.rows[i].get(b,{}).items():N[j]+=x*w
        return dict(N)
    def forward(self,prefix):
        w=bytes(prefix)
        if w.startswith(self.last):
            V=self.at;s=w[len(self.last):]
        else:V=self.initial;s=w
        for b in s:V=self.step(V,b);self.prefix_steps+=1
        self.last=w;self.at=V;return V
    def bins(self,prefix):
        """Unnormalized mixed moments: key -1 means exact STOP at prefix;
        byte b means all words beginning prefix+b. Prefix itself implicit."""
        V=self.forward(prefix);D=defaultdict(F)
        for i,x in V.items():
            if self.stop[i]:D[-1]+=x*self.stop[i]
            for b,R in self.rows[i].items():
                D[b]+=x*sum((w*self.H[j] for j,w in R.items()),F(0))
        D={b:v for b,v in D.items() if v}
        assert sum(D.values(),F(0))==sum((x*self.H[i] for i,x in V.items()),F(0))
        return D

def powword(q,a):return prod((x**k for x,k in zip(q,a) if k),start=F(1))
def multi(a):return F(factorial(sum(a)),L.fp(a))

class FirstBind:
    """Sequential exact marginal of a fixed total labeled allocation.
    The remaining counts INCLUDE as-yet unused possible binder labels.
    Selecting one binder type based on previously drawn values is fine;
    changing total binder count otherwise changes original model.
    """
    def __init__(self,sources,bounds,forbidden=(),limits=None,previous=None):
        self.sources=tuple(sources);self.bounds=tuple(bounds);self.forbidden=set(bytes(w) for w in forbidden);self.lex={};self.powers={};self.reused=0
        if len(self.sources)!=len(self.bounds) or any(not isinstance(x,int) or x<0 for x in self.bounds):raise ValueError('bounds')
        limits=limits or {}
        valid=previous is not None and len(previous.sources)==len(self.sources)
        for a in L.indices(self.bounds)[1:]:
            if valid and a in previous.powers and all(not k or x==y for k,x,y in zip(a,self.sources,previous.sources)):
                # Shared immutable graph; its single-prefix cache is an
                # optimization only and independent of forbidden names.
                self.powers[a]=copy(previous.powers[a]);self.powers[a].last=b'';self.powers[a].at=dict(self.powers[a].initial);self.powers[a].prefix_steps=0;self.reused+=1
            else:self.powers[a]=Power(self.sources,a,**limits)
        for w in self.forbidden:self.lex[w]=tuple(S.word(w) for S in self.sources)
        self.moments={}
        for a,Q in self.powers.items():
            z=Q.total-sum((powword(q,a) for q in self.lex.values()),F(0))
            if z<0:raise ArithmeticError('negative excluded moment')
            self.moments[a]=z
        self.refresh()
    def refresh(self):
        self.E=L.elementary(self.moments,self.bounds);self.Z=L.fp(self.bounds)*self.E.get(self.bounds,F(0))
    def remaining(self,t):
        if not isinstance(t,int) or not 0<=t<len(self.bounds) or not self.bounds[t]:raise ValueError('no remaining binder of this type')
        if not self.Z:raise ValueError('no feasible distinct names')
        return self.bounds[:t]+(self.bounds[t]-1,)+self.bounds[t+1:]
    def coeffs(self,r):
        for a in L.indices(r):
            e=self.E.get(L.subidx(r,a),F(0))
            if e:yield a,(-1)**sum(a)*multi(a)*e
    def identity_mass(self,t,w,raw=False):
        """Probability of specified complete lexical name for one label."""
        r=self.remaining(t);w=bytes(w)
        if w in self.forbidden:return F(0)
        q=tuple(S.word(w) for S in self.sources)
        if not q[t]:return F(0)
        m=sum((c*powword(q,a) for a,c in self.coeffs(r)),F(0))
        if m<0:raise ArithmeticError('negative exclusion coefficient')
        z=q[t]*L.fp(r)*m
        return z if raw else z/self.Z
    def law(self,t,prefix):
        """All next bytes and STOP, *conditionally* on current name prefix.
        One suffix product graph per mixed degree reused across prefixes."""
        r=self.remaining(t);p=bytes(prefix);ex=tuple((w,q) for w,q in self.lex.items() if w.startswith(p));N=defaultdict(F)
        for a,c in self.coeffs(r):
            d=a[:t]+(a[t]+1,)+a[t+1:];Q=self.powers[d];B=defaultdict(F,Q.bins(p))
            for w,q in ex:
                b=-1 if len(w)==len(p) else w[len(p)];B[b]-=powword(q,d)
            if any(v<0 for v in B.values()):raise ArithmeticError('negative restricted moment')
            for b,v in B.items():N[b]+=L.fp(r)*c*v
        if any(v<0 for v in N.values()):raise ArithmeticError('negative first-bind mass')
        z=sum(N.values(),F(0))
        if not p and z!=self.Z:raise AssertionError('first bind normalization')
        if z>self.Z:raise AssertionError('invalid prefix mass')
        return dict(prefix_probability=z/self.Z,conditional=None if not z else (N[-1]/z,tuple(N[b]/z for b in range(256))))
    def commit(self,t,w):
        """Condition on a selected/observed complete fresh name (positive
        probability) and consume one labeled binder slot of this type."""
        w=bytes(w);p=self.identity_mass(t,w)
        if p<=0:raise ValueError('impossible fresh name')
        old=self.Z;r=self.remaining(t);q=tuple(S.word(w) for S in self.sources)
        self.forbidden.add(w);self.lex[w]=q;self.bounds=r
        for a in self.moments:
            self.moments[a]-=powword(q,a)
            if self.moments[a]<0:raise ArithmeticError('negative remaining moment')
        self.refresh()
        if q[t]*self.Z!=p*old:raise AssertionError('conditional normalizer')
        return p
    def draw(self,t,randbelow,prefix=b'',max_steps=None):
        """Exact finite categorical sample per byte/STOP. If an explicit
        step budget ends first, returns incomplete prefix (not renorm), caller
        can resume. Returned name_prior_probability is complete-word mass under
        current binder prior, not conditional on supplied/resumed prefix.
        randbelow must be exactly uniform on each finite bound."""
        w=bytes(prefix);steps=0
        while max_steps is None or steps<max_steps:
            law=self.law(t,w)
            if law['conditional'] is None:raise ValueError('zero prefix')
            stop,v=law['conditional'];p=(stop,)+tuple(v);den=lcm(*(x.denominator for x in p));z=randbelow(den)
            if not isinstance(z,int) or not 0<=z<den:raise ValueError('randbelow')
            acc=0;choice=None
            for i,x in enumerate(p):
                acc+=x.numerator*(den//x.denominator)
                if z<acc:choice=i;break
            if choice is None:raise AssertionError('categorical mass')
            steps+=1
            if not choice:
                p0=self.commit(t,w)
                return dict(complete=True,word=w,name_prior_probability=p0,steps=steps)
            w+=bytes([choice-1])
        return dict(complete=False,prefix=w,steps=steps)
