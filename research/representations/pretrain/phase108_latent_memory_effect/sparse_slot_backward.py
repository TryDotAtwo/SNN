"""Exact sparse latent overwrite/retained-slot renewal backward scorer.

Old shadow singleton and all overwrite operations common across stored
states. Explicit active exceptions include denominator-only mismatch.
Positive affine range monoid; no subtraction, no dense time×state tape.
Independent reset doc, general nonnegative terminal state law.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from bisect import bisect_right,bisect_left
from donor_key_structure import Budget,Refuse

ID=(F(1),F(0))
def compose(x,y):
    # x(y(v)), earlier time map first.
    a,b=x;c,d=y;return a*c,a*d+b

def apply(x,v):return x[0]*v+x[1]

class Affine:
    """Backward contiguous insertion. Every dyadic node completed once.
    Query any fully inserted interval by ordered positive composition."""
    def __init__(self,n,B=None):
        self.n=n;self.N=1<<(max(1,n)-1).bit_length();self.T=[None]*(2*self.N);self.B=B or Budget();self.next=n-1
        self.B.retain(len(self.T))
        # Identity pad so any completed suffix block can join.
        for i in range(n,self.N):self.T[self.N+i]=ID
        for k in reversed(range(1,self.N)):
            if self.T[2*k] is not None and self.T[2*k+1]is not None:self.T[k]=compose(self.T[2*k],self.T[2*k+1]);self.B.charge('affine tree build')
    def insert(self,i,x):
        if i!=self.next or any(v<0 for v in x):raise ValueError('positive backward contiguous maps')
        self.next-=1;k=self.N+i;self.T[k]=tuple(x)
        while k>1:
            k//=2;a=self.T[k*2];b=self.T[k*2+1]
            if a is None or b is None:break
            if self.T[k]is not None:raise ArithmeticError('completed affine node twice')
            self.T[k]=compose(a,b);self.B.charge('affine tree build')
    def range(self,l,r):
        if not self.next<l<=r<=self.n:raise ValueError('fully inserted affine interval')
        if l==r:return ID
        l+=self.N;r+=self.N;A=ID;C=ID
        while l<r:
            if l&1:A=compose(A,self.T[l]);l+=1;self.B.charge('affine range compose')
            if r&1:r-=1;C=compose(self.T[r],C);self.B.charge('affine range compose')
            l//=2;r//=2
        return compose(A,C)

@dataclass(frozen=True)
class Read:
    extra:F
    arcs:tuple # (end, destination state, relative numerator)
    def __post_init__(self):
        if self.extra<0 or any(q<0 for j,s,q in self.arcs):raise ValueError('positive read row')

@dataclass(frozen=True)
class Row:
    normalizer:F
    shadow:F
    overwrite:tuple # (end, fixed destination state, relative numerator), independent old state
    active:tuple    # (state, Read), all changed rows incl mismatch
    def __post_init__(self):
        if self.normalizer<=0 or self.shadow<0 or any(q<0 for j,s,q in self.overwrite)or len({s for s,r in self.active})!=len(self.active):raise ValueError('proper common row')

class Chart:
    def __init__(self,rows,states,terminal=None,initial=0):
        self.rows=tuple(rows);self.N=len(self.rows);self.states=tuple(states);self.H=len(self.states);self.initial=initial
        if self.H<1 or len(set(self.states))!=self.H or initial not in self.states:raise ValueError('state carrier')
        self.term={s:F(1)for s in self.states}if terminal is None else {s:F(v)for s,v in terminal.items()}
        if set(self.term)!=set(self.states)or min(self.term.values())<0:raise ValueError('terminal law')
        self.A=sum(len(r.active)for r in self.rows);self.K=1
        for i,r in enumerate(self.rows):
            if any(s not in self.term for s,x in r.active):raise ValueError('active state')
            for j,s,q in tuple(r.overwrite)+tuple(x for s,R in r.active for x in R.arcs):
                if not i<j<=self.N or s not in self.term:raise ValueError('future endpoint')
                self.K=max(self.K,j-i)
    def dense(self,B=None):
        B=B or Budget();B.retain((self.N+1)*self.H);D=[{}for _ in range(self.N+1)];D[-1]=self.term.copy()
        for i in reversed(range(self.N)):
            r=self.rows[i];b=sum(q*D[j][s]for j,s,q in r.overwrite);A=dict(r.active)
            for s in self.states:
                z=r.normalizer;v=r.shadow*D[i+1][s]+b;B.charge('dense state rows')
                if s in A:
                    T=A[s];z+=T.extra;v+=sum(q*D[j][k]for j,k,q in T.arcs);B.charge('dense read terms',len(T.arcs))
                D[i][s]=v/z
        return D[0][self.initial],D,B.report()
    def sparse(self,B=None,trim=True):
        B=B or Budget();T=Affine(self.N,B);E={};live=0;peak=0;queries=0;cache={};exceptions=0
        class X:
            def __init__(self):self.times=[];self.values=[]
        def query(j,s):
            nonlocal queries
            k=j,s
            if k in cache:return cache[k]
            queries+=1;B.charge('sparse state query')
            A=E.get(s)
            if A:
                i=bisect_right(A.times,-j)-1
                if i>=0:e=-A.times[i];v=A.values[i]
                else:e=self.N;v=self.term[s]
            else:e=self.N;v=self.term[s]
            v=apply(T.range(j,e),v);cache[k]=v;return v
        for i in reversed(range(self.N)):
            cache.clear();r=self.rows[i];b=sum(q*query(j,s)for j,s,q in r.overwrite);B.charge('sparse overwrite terms',len(r.overwrite))
            # Compute every active exception before inserting current
            # common map. All arc endpoints strictly future.
            for s,R in r.active:
                x=(r.shadow*query(i+1,s)+b+sum(q*query(j,k)for j,k,q in R.arcs))/(r.normalizer+R.extra)
                B.charge('sparse active rows',1+len(R.arcs));exceptions+=1
                A=E.setdefault(s,X());A.times.append(-i);A.values.append(x);live+=1
                if trim:
                    # Future backward calls at step i'<=i have target
                    # <=i'+K<=i+K. Keep all exceptions through bound
                    # plus first beyond; later anchors never queried.
                    k=bisect_left(A.times,-(i+self.K))
                    if k>1:
                        cut=k-1;A.times=A.times[cut:];A.values=A.values[cut:];live-=cut
                peak=max(peak,live);B.retain(len(T.T)+live+len(cache))
            T.insert(i,(r.shadow/r.normalizer,b/r.normalizer))
        cache.clear();v=query(0,self.initial)
        return v,dict(active_exceptions=exceptions,retained_exceptions=live,peak_exception_records=peak,queries=queries,span=self.K,**B.report()),None if trim else(T,E,self.term)
    def route(self,B=None):
        """Select by transparent named upper for this implementation.
        Not an actual wall/RAM optimum. Dense exact fallback retained."""
        B=B or Budget()
        Q=1+sum(len(r.overwrite)+sum(1+len(x.arcs)for s,x in r.active)for r in self.rows)
        dense=self.N*self.H+sum(len(x.arcs)for r in self.rows for s,x in r.active)
        tree=4*max(1,self.N)+Q*(2*max(1,self.N).bit_length()+1)+self.A
        dm=(self.N+1)*self.H;sm=4*max(1,self.N)+min(self.A,self.H*(self.K+1))+max((len(r.overwrite)+sum(1+len(x.arcs)for s,x in r.active)for r in self.rows),default=0)
        denseok=B.records_cap is None or dm<=B.records_cap
        sparseok=B.records_cap is None or sm<=B.records_cap
        if denseok and (not sparseok or dense<=tree):
            v,D,R=self.dense(B);return v,dict(route='dense',dense_proxy=dense,sparse_proxy=tree,**R)
        v,R,E=self.sparse(B);return v,dict(route='sparse',dense_proxy=dense,sparse_proxy=tree,**R)

def anchor_join(left,right):
    """Positive augmented monoid for forward/backward mass dot query.
    Each interval owns anchor masses M, C at its left boundary. Leaf
    anchor at i precedes map T_i to the right neighbor."""
    A,B,M,C=left;a,b,m,c=right
    return A*a,A*b+B,M+m,C+A*c+B*m

def anchor_leaf(T,m,c):
    return T[0],T[1],m,c
