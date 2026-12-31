"""Typed observable multilinear term algebra (weighted tree series).
Exact finite-law calibration reference, no supplied arithmetic or raw corpus.
Strong rank premise and proper-output closure/fallback explicit.
"""
from fractions import Fraction as F
from itertools import product,combinations
from math import prod,lcm
import sympy as sp
from semantic_algebra import Leaf,Call,Operator,Atom,CodeEmitter,Mixture,Reader,uv,field

def mat(X):return sp.Matrix([[sp.Rational(x)for x in r]for r in X])
def frac(x):return F(int(x.p),int(x.q))
def zz(n):return uv(2*n if n>=0 else -2*n-1)
def unzz(x):return x//2 if not x%2 else -(x//2)-1
def vecwire(v):
    v=tuple(map(F,v));n=len(v);assert n
    D=lcm(*(x.denominator for x in v));Q=[int(x*D)for x in v]
    modes=[b'\1'+uv(D)+b''.join(zz(x)for x in Q)]
    L=[(i,x)for i,x in enumerate(Q)if x]
    modes.append(b'\2'+uv(D)+uv(len(L))+b''.join(uv(i)+zz(x)for i,x in L))
    if len(L)==1 and L[0][1]==D:modes.append(b'\0'+uv(L[0][0]))
    if all(x>=0 for x in Q)and sum(Q)==D and D&(D-1)==0 and all(x<D for x in Q):
        b=D.bit_length()-1;z=sum(x<<(b*i)for i,x in enumerate(Q[:-1]))
        modes.append(b'\3'+uv(b)+z.to_bytes((b*(n-1)+7)//8,'little'))
    return min(modes,key=lambda x:(len(x),x))
def vecread(r,n):
    a=r.take(1)[0]
    if a==0:
        i=r.u();assert i<n;return tuple(F(j==i)for j in range(n))
    if a==1:
        D=r.u();assert D>0;return tuple(F(unzz(r.u()),D)for _ in range(n))
    if a==2:
        D=r.u();assert D>0;v=[F(0)]*n
        for _ in range(r.u()):
            i=r.u();assert i<n and not v[i];v[i]=F(unzz(r.u()),D);assert v[i]
        return tuple(v)
    assert a==3;b=r.u();z=int.from_bytes(r.take((b*(n-1)+7)//8),'little')
    v=[]
    for _ in range(n-1):v.append(z&((1<<b)-1));z>>=b
    assert z==0;v.append((1<<b)-sum(v));assert min(v)>=0
    return tuple(F(x,1<<b)for x in v)
def decode_emitter(w,tags):
    r=Reader(w);a=r.take(1)
    if a==b'A':e=Atom(r.field())
    elif a==b'V':
        from valid_code import Code
        e=CodeEmitter(Code.load(r.field()),tags)
    else:
        assert a==b'M';e=Mixture([(F(r.u(),r.u()),decode_emitter(r.field(),tags))for _ in range(r.u())])
    assert r.i==len(w)and e.wire()==w;return e

def simplex(v):return all(x>=0 for x in v)and sum(v)==1
class Observable:
    def __init__(self,dim,lex,ops,table,emitters,base):
        self.dim=tuple(dim);self.lex=dict(lex);self.ops=tuple(ops);self.table=dict(table)
        self.emitters=tuple(tuple(E)for E in emitters);self.base=base
        assert len(self.dim)==len(self.emitters)and all(d>0 for d in self.dim)
        assert all(d==len(E)for d,E in zip(self.dim,self.emitters))
        assert all(len(v)==self.dim[t]for (t,s),v in self.lex.items())
        for j,o in enumerate(self.ops):
            for I in product(*(range(self.dim[t])for t in o.args)):
                assert len(self.table[j,I])==self.dim[o.out]
    def apply(self,j,vectors):
        o=self.ops[j];assert tuple(len(x)for x in vectors)==tuple(self.dim[t]for t in o.args)
        z=[F(0)]*self.dim[o.out]
        for I in product(*(range(len(x))for x in vectors)):
            p=prod(v[i]for v,i in zip(vectors,I))
            if p:
                for k,x in enumerate(self.table[j,I]):z[k]+=p*x
        return tuple(z)
    def eval(self,t,memo=None):
        if t is None:return None
        memo={}if memo is None else memo
        if t in memo:return memo[t]
        if isinstance(t,Leaf):
            v=self.lex.get((t.sort,t.raw));r=None if v is None else(t.sort,v)
        else:
            o=self.ops[t.symbol];A=tuple(self.eval(a,memo)for a in t.args)
            if any(x is None for x in A):r=None
            else:
                assert tuple(x[0]for x in A)==o.args
                r=(o.out,self.apply(t.symbol,tuple(x[1]for x in A)))
        memo[t]=r;return r
    def source(self,t):
        z=self.eval(t)
        if z is None:return self.base,False
        k,v=z
        # Proper fallback for unverified signed coordinates. Never silently call
        # this exact target semantics when positivity certificate fails.
        if not simplex(v):return self.base,False
        return Mixture(tuple((a,e)for a,e in zip(v,self.emitters[k])if a)),True
    def simplex_cert(self):return all(map(simplex,self.lex.values()))and all(map(simplex,self.table.values()))
    def wire(self):
        w=bytearray(b'OTA1'+uv(len(self.dim))+b''.join(map(uv,self.dim))+field(self.base.wire()))
        for E in self.emitters:
            for e in E:w+=field(e.wire())
        w+=uv(len(self.lex))
        for (t,s),v in sorted(self.lex.items()):w+=uv(t)+field(s)+vecwire(v)
        w+=uv(len(self.ops))
        for j,o in enumerate(self.ops):
            w+=field(o.raw_name)+uv(len(o.args))+b''.join(map(uv,o.args))+uv(o.out)
            for I in product(*(range(self.dim[t])for t in o.args)):w+=vecwire(self.table[j,I])
        return bytes(w)
    @classmethod
    def load(cls,w,tags):
        r=Reader(w);assert r.take(4)==b'OTA1';D=tuple(r.u()for _ in range(r.u()));B=decode_emitter(r.field(),tags)
        E=tuple(tuple(decode_emitter(r.field(),tags)for i in range(n))for n in D);L={}
        for _ in range(r.u()):
            t=r.u();s=r.field();assert (t,s)not in L;L[t,s]=vecread(r,D[t])
        O=[];A={}
        for j in range(r.u()):
            name=r.field();args=tuple(r.u()for _ in range(r.u()));t=r.u();O.append(Operator(name,args,t))
            for I in product(*(range(D[k])for k in args)):A[j,I]=vecread(r,D[t])
        M=cls(D,L,O,A,E,B);assert r.i==len(w)and M.wire()==w;return M

def recover(access,probes,rank_bound,lex,ops,emitter,base,indices=None):
    """Given exact observed law probes, recover basis-coordinate multilinear algebra.
    rank_bound must externally upper-bound full typed term Hankel rank.
    Each probe is extensional (one-hole context followed by a raw event).
    Emitter(access term) supplies exact proper full raw source, no hidden semantic labels.
    """
    assert len(access)==len(probes)==len(rank_bound)
    A=[];R=[];Inv=[];D=[]
    for t,(terms,C,cap)in enumerate(zip(access,probes,rank_bound)):
        H=mat([[p(a)for a in terms]for p in C]);r=H.rank();D.append(r)
        if r!=cap:return None,dict(status='full rank not certified',type=t,observed_rank=r,declared_bound=cap)
        I=tuple(H.T.rref()[1]);J=tuple(H.rref()[1])if indices is None else tuple(indices[t])
        assert len(I)==len(J)==r
        Z=H[list(I),list(J)]
        if Z.det()==0:return None,dict(status='singular chosen basis',type=t)
        A.append(tuple(terms[j]for j in J));R.append(tuple(C[i]for i in I));Inv.append(Z.inv())
    memo={}
    def state(t,u):
        k=t,u
        if k not in memo:memo[k]=tuple(map(frac,Inv[t]*sp.Matrix([sp.Rational(p(u))for p in R[t]])))
        return memo[k]
    L={(t,s):state(t,Leaf(s,t))for t,s in lex};T={}
    for j,o in enumerate(ops):
        for I in product(*(range(D[t])for t in o.args)):
            T[j,I]=state(o.out,Call(j,tuple(A[t][i]for t,i in zip(o.args,I))))
    E=tuple(tuple(emitter(t)for t in X)for X in A);M=Observable(D,L,ops,T,E,base)
    # All measured access/probe consistency: rank and chosen basis representation.
    for t,(terms,C)in enumerate(zip(access,probes)):
        for u in terms:
            v=state(t,u)
            for p in C:assert sum(a*p(w)for a,w in zip(v,A[t]))==p(u)
    return M,dict(status='rank-complete under premise',dimensions=D,probe_state_queries=len(memo),
                  transition_columns=len(T),bytes=len(M.wire()),simplex=M.simplex_cert())

def convex_coeff(v,vertices):
    """Exact finite hull membership by Carathéodory, no efficiency claim."""
    r=len(v);b=sp.Matrix([*[sp.Rational(x)for x in v],1]);N=len(vertices)
    for n in range(1,min(r+1,N)+1):
        for J in combinations(range(N),n):
            A=mat([[vertices[j][i]for j in J]for i in range(r)]+[[1]*n])
            if A.rank()!=n:continue
            I=tuple(A.T.rref()[1]);x=A[list(I),:].inv()*b[list(I),:]
            if all(a>=0 for a in x)and A*x==b:return tuple((j,frac(a))for j,a in zip(J,x)if a)
    return None
def invariant_polytope(M,vertices):
    """All-ground-term proper proof even when a dense basis tensor signed.
    Vertex coefficient vectors themselves simplex (known proper emitter convex combos).
    """
    V=tuple(tuple(v)for v in vertices);assert len(V)==len(M.dim)
    assert all(len(x)==n and simplex(x)for n,B in zip(M.dim,V)for x in B)and all(V)
    for (t,s),v in M.lex.items():
        if convex_coeff(v,V[t])is None:return False,('lex',t,s)
    for j,o in enumerate(M.ops):
        for A in product(*(V[t]for t in o.args)):
            z=M.apply(j,A)
            if convex_coeff(z,V[o.out])is None:return False,('op',j,A)
    return True,None

def deconvolve(design,observed):
    """Known causal mixture design A, exact observed event columns Y.
    If full column rank recover underlying term-event values; no unknown routing oracle.
    Validation is eventwise [0,1], full proper source separate.
    """
    A=mat(design);Y=mat(observed)
    if A.rank()!=A.cols:return None
    I=tuple(A.T.rref()[1]);X=A[list(I),:].inv()*Y[list(I),:]
    if A*X!=Y or any(x<0 or x>1 for x in X):return None
    return tuple(tuple(frac(x)for x in X.row(i))for i in range(X.rows))

def selftest():
    # Three hidden states, two raw categorical outputs (rank2). Context separates.
    E=(Atom(b'a'),Mixture(((F(1,2),Atom(b'a')),(F(1,2),Atom(b'b')))),Atom(b'b'))
    base=Mixture(((F(1,2),Atom(b'a')),(F(1,2),Atom(b'b'))))
    vals=(b'x',b'y',b'z');L={(0,x):tuple(F(i==j)for i in range(3))for j,x in enumerate(vals)}
    O=(Operator(b'u',(0,),0),Operator(b'v',(0,0),0));D={}
    for i,z in enumerate((1,0,2)):D[0,(i,)]=tuple(F(j==z)for j in range(3))
    q=(2,0,1,2,1,0,1,2,0)
    for I,z in zip(product(range(3),repeat=2),q):
        D[1,I]=tuple(F(3 if j==z else 1,5)for j in range(3))
    T=Observable((3,),L,O,D,(E,),base);assert T.simplex_cert()
    A=(tuple(Leaf(x,0)for x in vals),)
    def raw(t,y):return T.source(t)[0].mass(b'',y,True)
    C=((lambda t:raw(t,b'a'),lambda t:raw(t,b'b'),lambda t:raw(Call(0,(t,)),b'a')),)
    Z,M=recover(A,C,(3,),tuple(L),O,lambda t:T.source(t)[0],base);assert Z and M['simplex']
    B=Observable.load(Z.wire(),lambda q:b'')
    import random
    rng=random.Random(403);checks=0
    def term(d):
        if not d or rng.randrange(3)==0:return Leaf(rng.choice(vals),0)
        j=rng.randrange(2);return Call(j,tuple(term(d-1)for i in O[j].args))
    for _ in range(100):
        t=term(4);S,ok=B.source(t);assert ok
        for y in (b'a',b'b'):assert S.mass(b'',y,True)==raw(t,y);checks+=1
    # Invariant subset despite signed basis tensor on unreachable simplex vertices.
    L2={(0,b'x'):(F(1,2),F(1,2))};O2=(Operator(b'w',(0,),0),)
    T2={(0,(0,)):(F(2),F(-1)),(0,(1,)):(F(-1),F(2))}
    P=Observable((2,),L2,O2,T2,((Atom(b'a'),Atom(b'b')),),base)
    assert not P.simplex_cert()and invariant_polytope(P,(((F(1,2),F(1,2)),),))[0]
    # Exact source deconvolution from known raw plan mixtures.
    S=((F(3,4),F(1,4)),(F(1,4),F(3,4)));Y=((F(1),F(0)),(F(0),F(1)))
    assert deconvolve(S,S)==Y and deconvolve(((F(1,2),F(1,2)),)*2,((F(1,2),),)*2)is None
    return dict(rank=M['dimensions'],raw_emitter_rank=2,all_term_probe_checks=checks,wire=M['bytes'],simplex=True,
                signed_unreachable_polytope=True,causal_mixture_deconvolution=True)
if __name__=='__main__':print(selftest())
