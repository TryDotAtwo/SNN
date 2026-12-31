"""Finite-grid contraction and exact fallback implementations.
Static rational coefficient rows are compiled to integer sums and floor.
"""
from fractions import Fraction as F
from math import lcm
import hashlib
from time import perf_counter
import pretrain_native_relative_approx_20261231 as A
import pretrain_native_rational_relative_20261231 as C
import pretrain_native_relative_kernel_20261231 as W

def verify_v(M,v):
    A.positive(M);v=tuple(C.frac(x) for x in v)
    if len(v)!=M.n or any(x<=0 for x in v):raise ValueError('positive weight certificate')
    z=max((sum((v[j]*x for j,x in a),F(0))/v[i] for i,a in enumerate(M.P)),default=F(0))
    if z>=1:raise A.Limit('not strictly contractive')
    return v,z
def contraction(M,max_solve_records=None,v=None):
    """Cheap uniform norm first; then exact positive resolvent witness.
    Optional cap bounds augmented dense matrix entries only, not
    rational-arithmetic bit cost. Failure never proves impossibility
    unless exact solve proves no positive witness."""
    A.positive(M);t=perf_counter()
    if v is not None:
        v,g=verify_v(M,v);return v,g,dict(method='supplied',ops=0,seconds=perf_counter()-t)
    try:
        v,g=verify_v(M,(1,)*M.n);return v,g,dict(method='uniform',ops=0,seconds=perf_counter()-t)
    except A.Limit:pass
    n=M.n
    if max_solve_records is not None and n*(n+1)>max_solve_records:raise A.Limit('contraction probe matrix cap')
    X=[]
    for i,a in enumerate(M.P):
        z=[F(int(j==i)) for j in range(n)]
        for j,w in a:z[j]-=w
        X.append(z+[F(1)])
    ops=0
    for i in range(n):
        j=next((j for j in range(i,n) if X[j][i]),None)
        if j is None:raise A.Limit('singular contraction resolvent')
        X[i],X[j]=X[j],X[i];f=X[i][i]
        X[i]=[x/f for x in X[i]];ops+=n+1
        for j in range(n):
            if j==i or not X[j][i]:continue
            f=X[j][i];X[j]=[a-f*b for a,b in zip(X[j],X[i])];ops+=2*(n+1)
    try:v,g=verify_v(M,tuple(v[-1] for v in X))
    except (ValueError,A.Limit):raise A.Limit('no positive resolvent certificate')
    return v,g,dict(method='resolvent',ops=ops,records=n*(n+1),seconds=perf_counter()-t)

def integer_rows(M,scale):
    """Common per-target row denominator for P and actual scaled U.
    Compiled complete U rows per lane, no repeated rational GCD per step."""
    I=A.incoming(M);U=tuple(dict(v) for v in M.U);out=[]
    for i,v in enumerate(I):
        V=[u.get(i,F(0))*scale for u in U];d=lcm(*(x.denominator for j,x in v),*(x.denominator for x in V))
        out.append((d,tuple((j,int(d*x)) for j,x in v),tuple(int(d*x) for x in V)))
    return tuple(out)
def row_wire(T):
    return b''.join(W.uint(d)+W.uint(len(v))+b''.join(W.uint(i)+W.uint(x) for i,x in v)+b''.join(W.uint(x) for x in u) for d,v,u in T)

def read_rows(M,scale):
    out=[]
    for r,p in zip(M.R,M.prior):
        v=tuple((i,w/scale) for i,w in r);d=lcm(*(x.denominator for i,x in v),*(x.denominator for x in p))
        out.append((tuple((i,int(d*x)) for i,x in v),tuple(int(d*x) for x in p)))
    return tuple(out)
def read_wire(T):
    return b''.join(W.uint(len(v))+b''.join(W.uint(i)+W.uint(x) for i,x in v)+b''.join(W.uint(x) for x in u) for v,u in T)
def read_int(o,q,multiplier=1):
    A.query(o.M,q);V,P=o.reads[q];z=[]
    for c,p in enumerate(P):
        x=p*multiplier;o.L.ar('mul',p,multiplier)
        for i,w in V:
            a=o.get(i,c);o.L.ar('mul',a,w);v=w*a;o.L.ar('add',x,v);x+=v
        z.append(x)
    return z

class Grid:
    def __init__(self,M,eta,cert,allocate=True):
        A.positive(M)
        self.M=M;eta=F(eta)
        if not 0<eta<1:raise ValueError('positive tolerance')
        v,g,info=cert;self.v,self.gamma=verify_v(M,v)
        if self.gamma!=g:raise ValueError('contraction mismatch')
        self.certinfo=info
        B=max((sum((v[i]*x for i,x in u),F(0)) for u in M.U),default=F(0))/(1-g)
        self.deficit=sum(v,F(0))/(1-g)
        self.read_norm=tuple(max((x/v[i] for i,x in r),default=F(0)) for r in M.R)
        z=max((x*self.deficit/min(r) for x,r in zip(self.read_norm,M.prior)),default=F(0))
        self.f=max(0,A.ceil_log2(z/eta)) if z else 0
        self.scale=1<<self.f
        self.eta=tuple(x*self.deficit/(self.scale*min(r)) for x,r in zip(self.read_norm,M.prior))
        if max(self.eta)>eta:raise ArithmeticError('grid precision proof')
        self.bounds=tuple(int(B*self.scale/x) for x in v)
        self.widths=tuple(max(1,b.bit_length()) for b in self.bounds for c in range(M.A));self.payload_bits=sum(self.widths);self.payload_bytes=(self.payload_bits+7)//8;self.fields=None
        if allocate:self.allocate()
        self.rows=integer_rows(M,self.scale);self.reads=read_rows(M,self.scale);self.prepared=row_wire(self.rows)+read_wire(self.reads);self.L=A.Ledger()
        # finite-state operation has no horizon/clock dependence.
    def allocate(self):
        if self.fields is None:self.fields=A.Fields(self.widths)
        return self
    def snapshot_upper(self):return 36+len(W.uint(self.f))+sum(len(W.uint(x.numerator))+len(W.uint(x.denominator)) for x in self.v)+self.payload_bytes
    def get(self,i,c):
        self.L.read+=1;return self.fields.get(i*self.M.A+c)
    def step(self,k,y):
        A.event(self.M,k,y);F0=A.Fields(self.fields.widths)
        for i,(d,V,U) in enumerate(self.rows):
            for c in range(self.M.A):
                z=0 if k is None or c!=y else U[k]
                for j,w in V:
                    x=self.get(j,c);self.L.ar('mul',x,w);v=x*w;self.L.ar('add',z,v);z+=v
                self.L.ar('div',z,d);m=z//d
                if m>self.bounds[i]:raise ArithmeticError('grid bound')
                F0.put(i*self.M.A+c,m);self.L.write+=1
        self.fields=F0
    def law(self,q):return A.Law(read_int(self,q),self.eta[q])
    def snapshot(self):
        return b'RPG1'+hashlib.sha256(A.pack(self.M)).digest()+W.uint(self.f)+b''.join(W.uint(x.numerator)+W.uint(x.denominator) for x in self.v)+bytes(self.fields.buf)
    def reset(self):self.fields.buf[:]=b'\0'*len(self.fields.buf)
    def report(self):
        return dict(backend='grid',n=self.M.n,gamma=str(self.gamma),f=self.f,eta=tuple(map(str,self.eta)),contraction=self.certinfo,packed_payload_bits=self.fields.bits,state_payload_bytes=len(self.fields.buf),snapshot_bytes=len(self.snapshot()),compiled_table_bytes=len(self.prepared),model_bytes=len(A.pack(self.M)),scratch_payload_bytes=len(self.fields.buf),ledger=self.L.report())

def exact_scale(M):
    return lcm(*(x.denominator for T in (M.P,M.U) for v in T for i,x in v))
def exact_width(M,H,D):
    I=A.incoming(M);z=max((sum((x for j,x in v),F(0)) for v in I),default=F(0));u=max((x for v in M.U for i,x in v),default=F(0))
    # x_t <= max(1,z+u)^t; scaled integer state m_t=D^t*x_t.
    b=max(0,A.ceil_log2(D*max(1,z+u)))
    return max(1,H*b+1),max(1,H*A.ceil_log2(D)+1)
class Scaled:
    """Strong straightforward exact positive recurrence: common D,
    stored integer scaled states, actual finite packed fields."""
    def __init__(self,M,H,allocate=True):
        A.positive(M)
        if type(H) is not int or H<0:raise ValueError('horizon')
        self.M=M;self.H=H;self.t=0;self.D=exact_scale(M);self.L=A.Ledger()
        self.w,self.sd=exact_width(M,H,self.D);self.widths=(self.w,)*(M.n*M.A)+(self.sd,);self.payload_bits=sum(self.widths);self.payload_bytes=(self.payload_bits+7)//8;self.fields=None
        if allocate:self.allocate()
        self.rows=tuple(tuple((j,int(x*self.D)) for j,x in v) for v in A.incoming(M))
        self.U=tuple({i:int(x*self.D) for i,x in v} for v in M.U)
        self.reads=read_rows(M,1);self.prepared=b''.join(W.uint(len(v))+b''.join(W.uint(i)+W.uint(x) for i,x in v) for v in self.rows+tuple(tuple(sorted(v.items())) for v in self.U))+W.uint(self.D)+read_wire(self.reads)
    def allocate(self):
        if self.fields is None:
            self.fields=A.Fields(self.widths);self.fields.put(self.M.n*self.M.A,1)
        return self
    def snapshot_upper(self):return 36+2*len(W.uint(self.H))+self.payload_bytes
    def get(self,i,c):
        self.L.read+=1;return self.fields.get(i*self.M.A+c)
    def step(self,k,y):
        if self.t>=self.H:raise A.Limit('declared live horizon')
        A.event(self.M,k,y);M=self.M;n=M.n*M.A;S=self.fields.get(n);B=A.Fields(self.fields.widths);U={} if k is None else self.U[k]
        for i,V in enumerate(self.rows):
            for c in range(M.A):
                z=0
                if c==y and i in U:self.L.ar('mul',U[i],S);z=U[i]*S
                for j,w in V:
                    x=self.get(j,c);self.L.ar('mul',x,w);r=x*w;self.L.ar('add',z,r);z+=r
                B.put(i*M.A+c,z);self.L.write+=1
        self.L.ar('mul',S,self.D);B.put(n,S*self.D);self.fields=B;self.t+=1
    def law(self,q):return A.Law(read_int(self,q,self.fields.get(self.M.n*self.M.A)),F(0))
    def snapshot(self):
        return b'RPX1'+hashlib.sha256(A.pack(self.M)).digest()+W.uint(self.H)+W.uint(self.t)+bytes(self.fields.buf)
    def reset(self):
        self.fields.buf[:]=b'\0'*len(self.fields.buf);self.t=0;self.fields.put(self.M.n*self.M.A,1)
    def report(self):
        return dict(backend='scaled_exact',w=self.w,denominator_bits=self.sd,packed_payload_bits=self.fields.bits,state_payload_bytes=len(self.fields.buf),snapshot_bytes=len(self.snapshot()),compiled_table_bytes=len(self.prepared),model_bytes=len(A.pack(self.M)),scratch_payload_bytes=len(self.fields.buf),ledger=self.L.report())

class History:
    """Packed exact raw key/class tape, exact query by sparse reversed
    adjoint. No recurrent exact state shadow hidden in approximate modes."""
    def __init__(self,M,H,allocate=True):
        A.positive(M)
        if type(H) is not int or H<0:raise ValueError('horizon')
        self.M=M;self.H=H;self.t=0;self.w=max(1,(M.K*M.A).bit_length());self.payload_bits=H*self.w;self.payload_bytes=(self.payload_bits+7)//8;self.fields=None;self.L=A.Ledger();self.prepared=b''
        if allocate:self.allocate()
    def allocate(self):
        if self.fields is None:self.fields=A.UniformFields(self.H,self.w)
        return self
    def snapshot_upper(self):return 36+2*len(W.uint(self.H))+self.payload_bytes
    def step(self,k,y):
        if self.t>=self.H:raise A.Limit('declared live horizon')
        A.event(self.M,k,y);self.fields.put(self.t,0 if k is None else 1+k*self.M.A+y);self.t+=1;self.L.write+=1
    def law(self,q):
        A.query(self.M,q);M=self.M;R=dict(M.R[q]);v=list(M.prior[q])
        def dot(V,R):
            z=F(0)
            for i,x in V:
                y=R.get(i,F(0))
                if not y:continue
                self.L.ar('mul',x.numerator,x.denominator,y.numerator,y.denominator);r=x*y
                self.L.ar('add',z.numerator,z.denominator,r.numerator,r.denominator);z+=r
            return z
        for j in range(self.t-1,-1,-1):
            x=self.fields.get(j);self.L.read+=1
            if x:k,c=divmod(x-1,M.A);z=dot(M.U[k],R);v[c]+=z
            if j:R={i:x for i,a in enumerate(M.P) if (x:=dot(a,R))}
            if not R:break
        return A.Law(v,F(0))
    def snapshot(self):
        return b'RPH2'+hashlib.sha256(A.pack(self.M)).digest()+W.uint(self.H)+W.uint(self.t)+bytes(self.fields.buf)
    def reset(self):self.fields.buf[:]=b'\0'*len(self.fields.buf);self.t=0
    def report(self):
        return dict(backend='history_exact',w=self.w,packed_payload_bits=self.fields.bits,state_payload_bytes=len(self.fields.buf),snapshot_bytes=len(self.snapshot()),compiled_table_bytes=0,model_bytes=len(A.pack(self.M)),scratch_payload_bytes=None,ledger=self.L.report())
