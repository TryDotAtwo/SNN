"""Source-derived typed identity/form recombination, a new finite proper
query expert that can render outside prior complete donor values.
Old source recipes supply physical raw output roles and anchored renderer.
Latent parse occurrence weight selects identity atom and residual form.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from causal_native_package import Reader,u,blob,finish
from structured_soft_relation import Model as BaseModel
from phase234_query_library import decode as decode_old

@dataclass(frozen=True)
class Model:
    old:bytes
    rate:F
    detached:bool=False
    def __post_init__(self):
        BaseModel(self.old,self.rate,self.detached)
        _,_,G,D,w=decode_old(self.old)
        if G.query_delims or any(r.render.op is not None for r in D):raise ValueError('actual whole query anchored rendering; general first-cut factor separately')
    def wire(self):return b'QRF1'+blob(self.old)+bytes((self.detached,))+u(self.rate.numerator)+u(self.rate.denominator)
    @classmethod
    def read(cls,z):
        R=Reader(z)
        if R.raw(4)!=b'QRF1':raise ValueError('actual QRF1')
        old=R.blob();b=R.raw(1)[0]
        if b not in (0,1):raise ValueError('actual detached tag')
        M=cls(old,F(R.uint(),R.uint()),bool(b));finish(R,M.wire());return M

class Recombine:
    def __init__(self,A,atoms,C,occurrence):
        self.A=A;self.atoms=atoms;self.C=C;self.R=defaultdict(dict);self.occurrence=occurrence;self.cache={};self.F={}
        for a,D in C.items():
            for b,v in D.items():self.R[b][a]=v
    def form(self,w):
        if w in self.cache:return self.cache[w]
        O=tuple(self.occurrence(0,w));self.cache[w]=O;return O
    def slot(self,V):
        A=self.A;I=defaultdict(lambda:A.zero);M=defaultdict(lambda:A.zero);z=A.zero
        # Uniform prior over complete distinct actual raw donor values.
        # The common factor 1/|V| cancels conditional normalization.
        for w in V:
            for a,p,s,q in self.form(w):
                v=A.number(q);I[a]=A.add(I[a],v);M[p,s]=A.add(M[p,s],v);z=A.add(z,v)
        return dict(I),dict(M),z
    def compose(self,a,b):
        k=(a,b);A=self.A
        if k not in self.F:
            X=self.C.get(a,{});Y=self.R.get(b,{})
            if len(X)>len(Y):X,Y=Y,X
            self.F[k]=A.sum(A.mul(x,Y[j])for j,x in X.items()if j in Y)
        return self.F[k]
    def render_mass(self,a,w,M,z):
        A=self.A;s=self.atoms[a][1];k=0;Q=[]
        while True:
            j=w.find(s,k)
            if j<0:break
            q=M.get((w[:j],w[j+len(s):]))
            if q is not None:Q.append(q)
            k=j+1
        return A.div(A.sum(Q),z)
    def table(self,Q,inverse):
        """Full exact finite prior. `inverse` contains all actual complete
        target render-variable tuples from unchanged anchored renderer.
        Target enters ONLY final positive render mass. No query parse used
        to build dictionary, atom, form or relation prior.
        """
        A=self.A
        if not Q:return None,None,dict(active=False)
        V=tuple(tuple(sorted({v[j]for v,hit in Q}))for j in range(2));assert len(Q)==len(V[0])*len(V[1])==len({v for v,hit in Q});I0,M0,s0=self.slot(V[0]);I1,M1,s1=self.slot(V[1]);J=[];U=defaultdict(lambda:A.zero);V0=defaultdict(lambda:A.zero);z=A.zero
        if not s0[1]or not s1[1]:return None,None,dict(active=False)
        for a,x in I0.items():
            for b,y in I1.items():
                v=A.mul(A.mul(x,y),self.compose(a,b))
                if not v[1]:continue
                J.append((a,b,v));U[a]=A.add(U[a],v);V0[b]=A.add(V0[b],v);z=A.add(z,v)
        if not z[1]:return None,None,dict(active=False)
        if z[0]<=0:raise ArithmeticError('actual positive joint identity normalization unresolved')
        joint=det=A.zero
        for u,v in inverse:
            X={a:self.render_mass(a,u,M0,s0)for a in U};Y={b:self.render_mass(b,v,M1,s1)for b in V0}
            joint=A.add(joint,A.sum(A.mul(q,A.mul(X[a],Y[b]))for a,b,q in J));det=A.add(det,A.mul(A.sum(A.mul(q,X[a])for a,q in U.items()),A.sum(A.mul(q,Y[b])for b,q in V0.items())))
        return A.div(joint,z),A.div(det,A.mul(z,z)),dict(active=True,identities=[len(U),len(V0)],forms=[len(M0),len(M1)],nonzero_joint=len(J))
