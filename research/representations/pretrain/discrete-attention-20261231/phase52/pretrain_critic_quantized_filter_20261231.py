"""Uniform bounded-memory quantized positive raw filter.
Exact integer tickets, no mutable exact posterior shadow.
Positive-block certificate reuses approx_reset; no data or fit.
"""
from fractions import Fraction as F
from math import lcm,gcd
from itertools import product
import json,time
from approx_reset import coerce,block_certificate,filter_word,norm,row

def ceilq(x):return -((-x.numerator)//x.denominator)
def required_tickets(cert,target):
    if cert["status"]!="certified":return dict(status="unresolved_block")
    e=F(cert["epsilon"]);beta=F(cert["beta"]);c=F(target);n=cert["states"]
    if not 0<c<=1:raise ValueError("coverage")
    if n==1:return dict(status="certified",D=1,bits=0,theta=F(0),coverage=F(1))
    if c==1:return dict(status="unresolved_exact_target")
    theta=1/c-1
    dmax=theta*e/(2+theta*(2-e))
    need=ceilq(1/(beta*dmax))
    bits=max(1,(need-1).bit_length());D=1<<bits;delta=1/(D*beta)
    if not 0<delta<e/(2-e):raise AssertionError("stationary contraction")
    # Ratio spread recurrence theta' <= a(1-e)theta + a-1.
    a=(1+delta)/(1-delta);r=a*(1-e);t=2*delta/(e-delta*(2-e));v=1/(1+t)
    assert 0<=r<1 and v>=c
    if D>1:assert F(2,D*beta)>dmax
    return dict(status="certified",D=D,bits=bits,delta=delta,theta=t,coverage=v,contraction=r)

def state_bits(n,p,A,b):
    # one initial-state flag; n tickets fit exactly p bits each once
    # positive, except n=1 is implicit. Pending block raw symbols only.
    return 1+(0 if n==1 else n*p)+(b-1).bit_length()+(b-1)*(A-1).bit_length()
def state_bytes(n,p,A,b):return (state_bits(n,p,A,b)+7)//8
def plan(cert,target,byte_cap,max_replay_steps):
    if type(byte_cap)!=int or byte_cap<0 or type(max_replay_steps)!=int or max_replay_steps<0:raise ValueError("resource contract")
    r=required_tickets(cert,target)
    if r["status"]!="certified":return r
    n,A,b=(cert[k]for k in ("states","alphabet","block"));p=r["bits"];B=state_bytes(n,p,A,b)
    if B>byte_cap or b>max_replay_steps:return dict(r,status="unresolved_resource",required_bytes=B,replay_step_bound=b)
    return dict(r,payload_bytes=B,payload_bits=state_bits(n,p,A,b),block=b,states=n,alphabet=A,replay_step_bound=b)

def integer_row(p):
    p=tuple(map(F,p));d=lcm(*(v.denominator for v in p));a=tuple(int(v*d)for v in p);g=gcd(*a)
    return tuple(v//g for v in a)

def integer_matrix(M):
    d=lcm(*(v.denominator for r in M for v in r));A=tuple(tuple(int(v*d)for v in r)for r in M)
    return d,A
def step(v,A):
    return tuple(sum(x*y for x,y in zip(v,c))for c in zip(*A))
def round_tickets(v,D):
    z=sum(v)
    if z<=0:raise ValueError("impossible observation")
    q,r=zip(*(divmod(D*x,z)for x in v));a=list(q);left=D-sum(a)
    assert 0<=left<len(v)
    for i in sorted(range(len(v)),key=lambda i:(-r[i],i))[:left]:a[i]+=1
    assert sum(a)==D
    return tuple(a)

class Filter:
    """State is only (initial/active, tickets, short pending raw block).
    Static exact initial row and integer symbol kernels are model data.
    Every query may replay pending prefix; no exact original posterior.
    At positive block end, round actual approximate posterior once.
    """
    def __init__(self,M,initial,cert,resource_plan):
        self.M,self.n=coerce(M);self.A=tuple(sorted(self.M));self.ids={y:i for i,y in enumerate(self.A)}
        self.p0=tuple(map(F,initial))
        if len(self.p0)!=self.n or min(self.p0)<0 or sum(self.p0)!=1:raise ValueError("initial")
        # Public compile route prepare() checks all nonzero block products
        # once. Direct constructor requires a trusted emitted certificate
        # (not arbitrary invented eps,beta); exact kernel identity prevents
        # accidental reuse with an unrelated model. Recheck ticket bound.
        if cert["status"]!="certified"or resource_plan["status"]!="certified"or cert["states"]!=self.n or cert["alphabet"]!=len(self.A)or cert["kernel_key"]!=tuple(sorted(self.M.items())):raise ValueError("certificate/model identity")
        self.b=cert["block"];self.D=resource_plan["D"];self.p=resource_plan["bits"]
        self.c=F(resource_plan["coverage"])
        if type(self.p)!=int or self.p<0 or self.D!=1<<self.p or not 0<self.c<=1:raise ValueError("ticket plan")
        if self.n==1:
            if self.D!=1 or self.c!=1:raise ValueError("implicit singleton")
        else:
            e=F(cert["epsilon"]);delta=1/(self.D*cert["beta"])
            if not 0<delta<e/(2-e):raise ValueError("uncertified stationary tickets")
            theta=2*delta/(e-delta*(2-e))
            if self.c>1/(1+theta):raise ValueError("uncertified coverage")
        self.I=integer_row(self.p0)
        self.B={y:integer_matrix(A)for y,A in self.M.items()}
        self.t=None;self.pending=()
        self.width=state_bytes(self.n,self.p,len(self.A),self.b)
        self.max_row_sum=max(sum(r)for d,A in self.B.values()for r in A)
    def vector_int(self):
        v=self.I if self.t is None else self.t
        for y in self.pending:v=step(v,self.B[y][1])
        if not sum(v):raise ValueError("impossible raw history")
        return v
    def posterior(self):
        v=self.vector_int();return tuple(F(x,sum(v))for x in v)
    def probs(self):
        v=self.vector_int();z=sum(v);R=tuple(F(sum(step(v,A)),d*z)for d,A in (self.B[y]for y in self.A));assert sum(R)==1
        return R
    def observe(self,y):
        if y not in self.ids:raise ValueError("raw symbol")
        v=step(self.vector_int(),self.B[y][1])
        if not sum(v):raise ValueError("impossible raw history")
        if len(self.pending)+1==self.b:
            t=round_tickets(v,self.D)
            if any(x<=0 for x in t):raise AssertionError("positive block floor/ticket proof")
            self.t=t;self.pending=()
        else:self.pending=self.pending+(y,)
    def pack(self):
        A=len(self.A);bits=(A-1).bit_length();h=(self.b-1).bit_length();z=int(self.t is not None);o=1
        if self.n>1:
            for v in (self.t if self.t is not None else (0,)*self.n):
                if not 0<=v<self.D:raise AssertionError
                z|=v<<o;o+=self.p
        z|=len(self.pending)<<o;o+=h
        for y in self.pending:z|=self.ids[y]<<o;o+=bits
        return z.to_bytes(self.width,"little")
    def restore(self,z):
        if len(z)!=self.width:raise ValueError("packed state size")
        old=self.t,self.pending
        x=int.from_bytes(z,"little");active=x&1;x>>=1
        if self.n==1:t=(1,) if active else None
        else:
            v=tuple((x>>(self.p*i))&(self.D-1)for i in range(self.n));x>>=self.p*self.n
            if active:
                if min(v)<=0 or sum(v)!=self.D:raise ValueError("ticket sum/support")
                t=v
            else:
                if any(v):raise ValueError("initial ticket padding")
                t=None
        h=(self.b-1).bit_length();n=x&((1<<h)-1);x>>=h;bits=(len(self.A)-1).bit_length()
        if n>=self.b:raise ValueError("pending length")
        ids=tuple((x>>(bits*i))&((1<<bits)-1)for i in range(n))
        if any(v>=len(self.A)for v in ids):raise ValueError("raw index")
        self.t=t;self.pending=tuple(self.A[i]for i in ids)
        try:
            if self.pack()!=z:raise ValueError("noncanonical padding")
            self.vector_int()
        except Exception:
            self.t,self.pending=old;raise
    def arithmetic_bound(self):
        # Integer row sum <= max(initial_sum,D)*max_rowsum^b.
        # ceil bit bound conservatively computed without huge powers.
        b0=max(sum(self.I),self.D).bit_length()+self.b*self.max_row_sum.bit_length()
        return dict(row_sum_bits_upper=b0,round_numerator_bits_upper=b0+self.p+1,
                    max_query_denominator_bits_upper=b0+max(d.bit_length()for d,A in self.B.values()),
                    replay_steps=self.b,packed_state_bytes=self.width)

def prepare(M,initial,b,target,byte_cap,max_replay_steps,max_products=None):
    cert=block_certificate(M,b,max_products);p=plan(cert,target,byte_cap,max_replay_steps)
    if p["status"]!="certified":return None,cert,p
    return Filter(M,initial,cert,p),cert,p

def spread(p,q):
    v=[x/y for x,y in zip(p,q)if y]
    assert v and all((x==0)==(y==0)for x,y in zip(p,q))
    return max(v)/min(v)-1

def control():
    t=time.perf_counter();checks=0;rec=[]
    cases=(
      ({0:((F(3,8),F(1,8)),(F(1,8),F(1,4))),
        1:((F(1,4),F(1,4)),(F(3,8),F(1,4)))},1),
      ({0:((F(1,4),F(1,4)),(F(1,2),F(0))),
        1:((F(1,8),F(3,8)),(F(1,2),F(0)))},2))
    for M0,b in cases:
        M,n=coerce(M0)
        for c in (F(9,10),F(99,100),F(999,1000)):
            initial=(F(1,3),F(2,3));f,cert,p=prepare(M,initial,b,c,32,4,100)
            assert f is not None
            for w in product(M,repeat=6):
                x=initial;f.t=None;f.pending=()
                for y in w:
                    q=f.posterior();v=f.probs();exact=tuple(sum(row(x,M[z]))for z in f.A)
                    assert all(a>=p["coverage"]*d and d>=p["coverage"]*a for a,d in zip(exact,v))
                    assert spread(x,q)<=p["theta"]
                    f.observe(y);x=norm(row(x,M[y]))
                    z=f.pack();old=f.posterior();f.restore(z);assert f.posterior()==old and len(z)==p["payload_bytes"]
                    checks+=3
                assert spread(x,f.posterior())<=p["theta"];checks+=1
            # Longer deterministic tape tests uniform bound, not empirical fit.
            f.t=None;f.pending=();x=initial
            for y in tuple((0,1,1,0)*32):
                f.observe(y);x=norm(row(x,M[y]));assert spread(x,f.posterior())<=p["theta"];checks+=1
            rec.append(dict(block=b,epsilon=str(cert["epsilon"]),beta=str(cert["beta"]),target=str(c),
                D=p["D"],bits=p["bits"],coverage=str(p["coverage"]),payload_bytes=p["payload_bytes"],arithmetic=f.arithmetic_bound()))
    return dict(cases=rec,checks=checks,seconds=time.perf_counter()-t,
        scope="exact constructed filter controls; no data or throughput claim")
if __name__=="__main__":print(json.dumps(control()))
