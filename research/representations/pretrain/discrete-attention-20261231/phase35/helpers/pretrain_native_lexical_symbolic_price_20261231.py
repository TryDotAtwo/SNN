"""Exact symbolic rational-operation pricing of the SCC M-matrix solver.

For a transient substochastic chain, I-T is a nonsingular M-matrix.
Unpivoted elimination has positive pivots, nonpositive offdiagonals,
and no offdiagonal fill cancellation. For nonnegative RHS, triangular
substitution has no cancellation either. Thus the arithmetic operations
actually executed by the sparse-skip dense LU reference are determined
by positive support and RHS support alone. Not a wall-time estimator.
"""
import pretrain_native_lexical_resolvent_20261231 as R

class Local:
    def __init__(self,rows):
        n=len(rows);self.n=n
        A=[(1<<i)|sum(1<<j for j,w in r.items() if w and j!=i) for i,r in enumerate(rows)]
        ops=sum(sum(bool(w) for w in r.values()) for r in rows);updates=0
        for k in range(n):
            H=A[k]&~((1<<(k+1))-1);m=H.bit_count()
            for i in range(k+1,n):
                if A[i]>>k&1:
                    ops+=1+2*m;A[i]|=H;updates+=1
        self.A=tuple(A);col=[0]*n
        for i,m in enumerate(A):
            while m:
                b=m&-m;m-=b;col[b.bit_length()-1]|=1<<i
        self.columns=tuple(col);self.factor_ops=ops;self.symbolic_updates=updates;self.solve_symbolic_updates=0
    def solve(self,rhs,transpose=False):
        n=self.n;y=sum(1<<i for i,v in enumerate(rhs) if v)
        if not y:return (False,)*n,0
        A=self.columns if transpose else self.A;ops=0
        for i in range(n):
            q=A[i]&((1<<i)-1)&y
            ops+=2*q.bit_count()
            if q:y|=1<<i
        x=0
        for i in range(n-1,-1,-1):
            q=A[i]&~((1<<(i+1))-1)&x
            ops+=2*q.bit_count()
            if q or y>>i&1:x|=1<<i
        ops+=n;self.solve_symbolic_updates+=2*n
        return tuple(bool(x>>i&1) for i in range(n)),ops

class Symbolic:
    def __init__(self,rows):
        self.rows=tuple(rows);self.C,self.where,self.cross=R.graph_shape(rows);self.F=[]
        for G in self.C:self.F.append(Local(R.inscope(rows,G)))
        self.factor_ops=sum(x.factor_ops for x in self.F);self.symbolic_updates=sum(x.symbolic_updates for x in self.F)
        self.cross_symbolic_updates=0
    def suffix(self,rhs):
        x=[False]*len(rhs);ops=0
        for g in range(len(self.C)-1,-1,-1):
            G=self.C[g];b=[]
            for i in G:
                v=bool(rhs[i])
                for j,w in self.rows[i].items():
                    if self.where[j]!=g and w:
                        self.cross_symbolic_updates+=1
                        if x[j]:v=True;ops+=2
                b.append(v)
            z,q=self.F[g].solve(b);ops+=q
            for i,v in zip(G,z):x[i]=v
        return tuple(x),ops
    def visits(self,initial):
        x=[False]*len(initial);ops=0;b=list(map(bool,initial))
        for g,G in enumerate(self.C):
            z,q=self.F[g].solve([b[i] for i in G],True);ops+=q
            for i,v in zip(G,z):
                x[i]=v
                if v:
                    for j,w in self.rows[i].items():
                        if self.where[j]!=g and w:b[j]=True;ops+=2;self.cross_symbolic_updates+=1
        return tuple(x),ops
    def bookkeeping(self):return self.symbolic_updates+self.cross_symbolic_updates+sum(x.solve_symbolic_updates for x in self.F)

def direct_price(rows,stop,alpha,structure=None):
    A,T=R.direct_structure(rows,stop,alpha) if structure is None else structure
    F=Symbolic(T);x,s=F.visits([alpha[i] for i in A]);o=F.factor_ops+s
    return dict(ops=o,factor=F.factor_ops,solve=s,symbolic_updates=F.bookkeeping())

def boundary_price(S,views,reduced=None):
    F=Symbolic(S.R);_,p=F.suffix(S.f)
    targets=set(j for R0 in S.B for j,w in R0.items() if w)
    for j in sorted(targets):
        _,q=F.suffix(tuple(bool(R0.get(j)) for R0 in S.B));p+=q
    prep=F.factor_ops+p;out=[];symbolic=0
    for k,(rows,stop,alpha) in enumerate(views):
        D=S.reduced_shape(rows,stop,alpha) if reduced is None else reduced[k]
        A=D['active'];T=R.inscope(D['rows'],A);G=Symbolic(T);x,z=G.visits(tuple(D['initial'][i] for i in A))
        assert all(x)
        b=[bool(alpha[v]) for v in S.U]
        for i in A:
            for j,w in rows[S.A[i]].items():
                if w and j in S.ui:b[S.ui[j]]=True
        _,v=F.visits(b)
        ops=D['assembly_bound']+D['back_ops']+G.factor_ops+z+v
        out.append(dict(ops=ops,assembly=D['assembly_bound']+D['back_ops'],factor=G.factor_ops,solve=z,fixed_transpose=v))
        symbolic+=G.bookkeeping()
    return dict(ops=prep+sum(x['ops'] for x in out),prep=prep,candidates=out,symbolic_updates=symbolic+F.bookkeeping())
