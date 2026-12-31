"""Exact rational simplex feasibility in a finite convex hull.
Phase-I with artificial basis, Bland pivot, checked primal/dual witness.
No floating-point solver or approximate infeasibility certificate."""
from fractions import Fraction as F
from time import perf_counter

class Limit(RuntimeError):pass

class PhaseOne:
    def __init__(self,A,b,*,max_records=None,max_pivots=None):
        t=perf_counter();A=tuple(tuple(v) for v in A);b=tuple(b)
        if not A or len(A)!=len(b):raise ValueError('nonempty equality system')
        m=len(A[0]);d=len(A)
        if not m or any(len(v)!=m for v in A):raise ValueError('columns')
        if any(not isinstance(x,(int,F)) for row in A for x in row) or any(not isinstance(x,(int,F)) for x in b):raise ValueError('exact rationals')
        if any(x is not None and (type(x)is not int or x<0) for x in (max_records,max_pivots)):raise ValueError('LP caps')
        self.columns=m;self.constraints=d;self.records=(d+1)*(m+d+1);self.pivots=0;self.scalar_ops=0;self.feasible=None;self.solution=None;self.dual=None;self.objective=None;self.reason=None
        if max_records is not None and self.records>max_records:self.reason='tableau record cap';self.seconds=perf_counter()-t;return
        sign=tuple(-1 if x<0 else 1 for x in b);N=m+d
        T=[[F(s)*x for x in row]+[F(int(i==j)) for j in range(d)] for i,(s,row) in enumerate(zip(sign,A))]
        rhs=[F(s)*x for s,x in zip(sign,b)];B=list(range(m,N));used=set(B)
        r=[-sum((T[i][j] for i in range(d)),F(0)) for j in range(m)]+[F(0)]*d
        z=sum(rhs,F(0));self.scalar_ops+=(d*m+d) # initial reductions
        while z:
            j=next((j for j in range(N) if j not in used and r[j]<0),None)
            if j is None:break
            if max_pivots is not None and self.pivots>=max_pivots:
                self.reason='tableau pivot cap';self.seconds=perf_counter()-t;return
            rr=[(rhs[i]/T[i][j],B[i],i) for i in range(d) if T[i][j]>0];self.scalar_ops+=len(rr)
            if not rr:raise ArithmeticError('phase-I objective unbounded below')
            _,k,p=min(rr);v=T[p][j];T[p]=[x/v for x in T[p]];rhs[p]/=v;self.scalar_ops+=N+1
            for i in range(d):
                if i==p:continue
                c=T[i][j]
                if not c:continue
                T[i]=[x-c*y for x,y in zip(T[i],T[p])];rhs[i]-=c*rhs[p];self.scalar_ops+=2*(N+1)
            c=r[j];r=[x-c*y for x,y in zip(r,T[p])];z+=c*rhs[p];self.scalar_ops+=2*(N+1)
            B[p]=j;used.remove(k);used.add(j);self.pivots+=1
            if z<0 or any(x<0 for x in rhs):raise ArithmeticError('phase-I primal feasibility')
        self.objective=z
        if not z:
            x={j:v for j,v in zip(B,rhs) if j<m and v}
            if any(v<=0 for v in x.values()) or any(sum((row[j]*v for j,v in x.items()),F(0))!=u for row,u in zip(A,b)):raise ArithmeticError('primal certificate')
            self.feasible=True;self.solution=x
        else:
            y=tuple(s*(1-r[m+i]) for i,s in enumerate(sign))
            if sum((u*v for u,v in zip(y,b)),F(0))!=z or any(sum((y[i]*A[i][j] for i in range(d)),F(0))>0 for j in range(m)):raise ArithmeticError('dual separator')
            self.feasible=False;self.dual=y
        self.seconds=perf_counter()-t
    def report(self):
        return dict(feasible=self.feasible,columns=self.columns,constraints=self.constraints,tableau_records=self.records,
            pivots=self.pivots,named_scalar_ops=self.scalar_ops,objective=self.objective,reason=self.reason,seconds=self.seconds)
