"""Positive source-only soft atom relational query reweighting.
All prior donor assignments from an actual existing physical renderer.
Exact code-parse expected occurrence count products between distinct
observed slots, actual weighted two-relation composition, same-domain
matched independent marginals. Proper new law (size-biased witness),
not expectation of normalized semantic posterior worlds.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from causal_native_package import Reader,u,blob,finish
from phase234_query_library import decode as decode_old

@dataclass(frozen=True)
class Model:
    old:bytes
    rate:F
    detached:bool=False
    def __post_init__(self):
        if not 0<self.rate<1 or type(self.detached)is not bool:raise ValueError('actual strict old reserve')
        _,_,G,D,w=decode_old(self.old)
        if not D or any(len(r.render.variables)!=2 or len(set(r.render.variables))!=2 or r.arity!=2 or r not in set(r.independent())for r in D):raise ValueError('actual full binary independent prior renderer interface; general factor graph separate')
        if {t for q in G.templates for t in q.namespaces}!={0}:raise ValueError('actual single compatible raw atom namespace bridge')
    def wire(self):return b'QRM1'+blob(self.old)+bytes((self.detached,))+u(self.rate.numerator)+u(self.rate.denominator)
    @classmethod
    def read(cls,z):
        R=Reader(z)
        if R.raw(4)!=b'QRM1':raise ValueError('actual QRM1')
        old=R.blob();b=R.raw(1)[0]
        if b not in (0,1):raise ValueError('actual same-domain detached tag')
        M=cls(old,F(R.uint(),R.uint()),bool(b));finish(R,M.wire());return M

class Factors:
    def __init__(self,A,words,ports,moment):
        self.A=A;self.moment=moment;self.cache={};self.C=defaultdict(dict);self.R=defaultdict(dict);self.left={};self.right={}
        V=tuple(self.mu(ns,w)for ns,w in words)
        for J in ports:
            for i in J:
                for j in J:
                    if i==j:continue
                    for a,x in V[i].items():
                        for b,y in V[j].items():
                            q=A.mul(x,y);D=self.C[a];D[b]=A.add(D.get(b,A.zero),q)
        for a,D in self.C.items():
            for b,v in D.items():self.R[b][a]=v
    def mu(self,ns,w):
        k=ns,w
        if k not in self.cache:self.cache[k]={a:self.A.number(v)for a,v in self.moment(ns,w).items()if v}
        return self.cache[k]
    def transform(self,w,side):
        H=self.left if side==0 else self.right;D=self.C if side==0 else self.R;A=self.A
        if w in H:return H[w]
        V={}
        for a,x in self.mu(0,w).items():
            for b,y in D.get(a,{}).items():V[b]=A.add(V.get(b,A.zero),A.mul(x,y))
        H[w]=V;return V
    def pair(self,u,v):
        A=self.A;X=self.transform(u,0);Y=self.transform(v,1)
        if len(X)>len(Y):X,Y=Y,X
        return A.sum(A.mul(x,Y[j])for j,x in X.items()if j in Y)
    def table(self,Q):
        """Actual full prior assignment table. Nothing selected by hit.
        Detached matches the EXACT candidate raw-variable marginals,
        requiring complete distinct Cartesian domain (proved per table).
        """
        if not Q:return None,None,False,0
        A=self.A;U=defaultdict(lambda:A.zero);V=defaultdict(lambda:A.zero);H=A.zero;Q0={};hits=[]
        for (u,v),hit in Q:
            if (u,v)in Q0:raise ValueError('actual distinct prior variable assignments')
            q=self.pair(u,v);Q0[u,v]=q;U[u]=A.add(U[u],q);V[v]=A.add(V[v],q);H=A.add(H,q)
            if hit:hits.append((u,v))
        if len(Q0)!=len(U)*len(V):raise ValueError('actual full Cartesian independent donor support needed for equal raw marginals')
        if not H[1]:return None,None,False,0
        if H[0]<=0:raise ValueError('actual positive factor normalization unresolved')
        joint=A.div(A.sum(Q0[k]for k in hits),H);detach=A.div(A.sum(A.mul(U[u],V[v])for u,v in hits),A.mul(H,H));return joint,detach,True,sum(bool(q[1])for q in Q0.values())
