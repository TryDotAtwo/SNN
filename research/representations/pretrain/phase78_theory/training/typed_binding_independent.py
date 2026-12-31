"""Strong independent local operation table control (same paid schema/base).
Each causal context chooses its own arbitrary local argument subset,
default and sparse output rows. Unknown local arity exact. No shared
operation law; no repeated base/schema overhead across contexts.
"""
from typed_binding_operation import *
from itertools import combinations

@dataclass(frozen=True)
class Row:
    selectors:tuple
    default:int
    rows:tuple
    active:bool=True
    def wire(self,S):
        w=S.width
        if not self.active:
            if self.selectors or self.rows or S.outputs[self.default]is not None:raise ValueError('inactive contextual op')
            return b'\0'
        return put(len(self.selectors)+1)+b''.join(map(put,self.selectors))+self.default.to_bytes(w,'little')+put(len(self.rows))+b''.join(b''.join(map(put,k))+y.to_bytes(w,'little')for k,y in self.rows)
    def output(self,x):return dict(self.rows).get(tuple(x[j]for j in self.selectors),self.default)

@dataclass(frozen=True)
class Independent:
    base:bytes
    schema:Schema
    rows:tuple
    gate:tuple
    def wire(self):
        if len(self.rows)!=len(self.schema.contexts):raise ValueError('context table count')
        return b'TBI1'+field(self.base)+field(self.schema.wire())+b''.join(map(put,self.gate))+b''.join(r.wire(self.schema)for r in self.rows)
    @classmethod
    def read(cls,z,base):
        if z[:4]!=b'TBI1':raise ValueError('independent op magic')
        B,p=readfield(z,4);q,p=readfield(z,p);S=Schema.read(q);a,p=get(z,p);b,p=get(z,p);R=[];w=S.width
        if B!=base or min(a,b)<1 or gcd(a,b)!=1:raise ValueError('same base/gate')
        def out(p):
            if p+w>len(z):raise ValueError('output extent')
            return int.from_bytes(z[p:p+w],'little'),p+w
        for T in S.contexts:
            n,p=get(z,p)
            if n==0:
                if None not in S.outputs:raise ValueError('inactive output absent')
                R.append(Row((),S.outputs.index(None),(),False));continue
            J=[]
            for _ in range(n-1):j,p=get(z,p);J.append(j)
            if J!=sorted(set(J))or any(not 0<=j<len(T)for j in J):raise ValueError('local slots')
            d,p=out(p);k,p=get(z,p);A=[]
            for _ in range(k):
                q=[]
                for j in J:v,p=get(z,p);q.append(v)
                y,p=out(p)
                if any(not 0<=v<S.sizes[T[j]]for j,v in zip(J,q))or not 0<=y<len(S.outputs)or y==d:raise ValueError('local typed row')
                A.append((tuple(q),y))
            if A!=sorted(set(A))or len({k for k,y in A})!=len(A)or not 0<=d<len(S.outputs):raise ValueError('local row order')
            R.append(Row(tuple(J),d,tuple(A)))
        M=cls(B,S,tuple(R),(a,b))
        if p!=len(z)or M.wire()!=z:raise ValueError('canonical independent code')
        return M
    def output(self,e):c,x=self.schema.env(e);return self.rows[c].output(x)
    def call(self,e):return self.schema.outputs[self.output(e)]

def fixed_row(S,X,F0,J,bit_cap=None):
    K=tuple(tuple(x[j]for j in J)for x in X);P=partition(K);G=groups(P);T=tuple(tuple(checked_prod((F0[i][y]for i in I),bit_cap)for y in range(len(S.outputs)))for I in G);V=tuple(K[I[0]]for I in G);best=F(0);R=None
    for d in range(len(S.outputs)):
        Z=Row(J,d,());f=len(Z.wire(S));raw=checked_prod((q[d]for q in T),bit_cap);p=raw/F(1<<(8*f))
        if p>best:best=p;R=Z
        A=[]
        for i,q in enumerate(T):
            Y=[y for y in range(len(q))if y!=d]
            if not Y:continue
            y=max(Y,key=lambda y:q[y]);k=sum(map(ul,V[i]))+S.width;A.append((q[y]/q[d]/F(1<<(8*k)),i,y,k))
        A.sort(reverse=True);B=[]
        for n,(_,i,y,k)in enumerate(A,1):
            raw=checked_prod((raw,T[i][y]/T[i][d]),bit_cap);f+=k;B.append((V[i],y));p=raw/F(1<<(8*(f+ul(n)-ul(0))))
            if p>best:
                R=Row(J,d,tuple(sorted(B)));best=p
    if None in S.outputs:
        Z=Row((),S.outputs.index(None),(),False);raw=checked_prod((q[Z.default]for q in F0),bit_cap);p=raw/F(1<<(8*len(Z.wire(S))))
        if p>best:best=p;R=Z
    return R,best

def fit_independent(base,L):
    """Exact separable pointwise independent/context-local paid optimum."""
    st=perf_counter();S=L.S;R=[];V=F(1);n=0
    for c,C in enumerate(S.contexts):
        I=[i for i,e in enumerate(L.E)if e[0]==c];X=tuple(L.E[i][1]for i in I);F0=tuple(L.V[i]for i in I);best=F(0);row=None
        for k in range(len(C)+1):
            for J in combinations(range(len(C)),k):
                Y,p=fixed_row(S,X,F0,J,L.bit_cap);n+=1
                if p>best:best=p;row=Y
        V*=best;R.append(row)
    M=Independent(base,S,tuple(R),L.gate);X=Independent.read(M.wire(),base);raw=checked_prod((q[X.output(e)]for e,q in zip(L.E,L.V)),L.bit_cap);p=raw/F(1<<(8*(len(M.wire())-len(base))))
    const=len(b'TBI1'+field(base)+field(S.wire())+b''.join(map(put,L.gate)))-len(base)
    if p!=V/F(1<<(8*const)):raise AssertionError('separable actual independent fee')
    return (X if p>1 else None),max(F(1),p),dict(local_projection_solves=n,seconds=perf_counter()-st,bytes=len(X.wire()),raw=raw,active_paid=p,off=p<=1)

def same_law_independent(M,environments):
    """Exact given shared column binding only, cheapest independent
    default/table encoding preserving selected law on supplied envs.
    Not independently optimized latent raw baseline."""
    S=M.schema;R=[]
    for c in range(len(S.contexts)):
        J=tuple(sorted({x.selectors[c]for x in M.columns}));Q={}
        for e in environments:
            if e[0]!=c:continue
            k=tuple(e[1][j]for j in J);v=M.output(e)
            if k in Q and Q[k]!=v:raise AssertionError('local projected consistency')
            Q[k]=v
        O=[Row(J,d,tuple(sorted((k,y)for k,y in Q.items()if y!=d)))for d in range(len(S.outputs))]
        if None in S.outputs and all(S.outputs[y]is None for y in Q.values()):O.append(Row((),S.outputs.index(None),(),False))
        R.append(min(O,key=lambda r:(len(r.wire(S)),r.wire(S))))
    X=Independent(M.base,S,tuple(R),M.gate);Y=Independent.read(X.wire(),M.base)
    if any(Y.output(e)!=M.output(e)for e in environments):raise AssertionError('independent selected law')
    return Y
