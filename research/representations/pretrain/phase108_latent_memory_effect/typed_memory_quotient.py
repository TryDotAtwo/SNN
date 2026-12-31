"""Joint learned neutral-writer memory representation and read program.

All-use latest-write transpose over arbitrary state-independent positive
no-write DAG. Writer delivery weights are old full raw forward masses
and do not depend on unobserved stored coding while read OFF.

Actual MWR1: choose writer-class partition (discard state0), one read
operation per (latent alias, causal reader key), shared program dictionary
and physical packed references. Fixed-rate finite paid raw LOWER may be
used as additive reward, not only derivative; whole decoded raw replay
remains authority. No source data here.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from functools import lru_cache
from donor_key_structure import Budget,Refuse
from operator_syntax import put,get,field,readfield,pack,unpack

@dataclass(frozen=True)
class Delivery:
    end:int
    key:int
    value:object
    mass:F # old forward complete write delivery, before no-write propagation

@dataclass(frozen=True)
class CreditDoc:
    no_write:tuple # per boundary (j,positive old relative coefficient); retains prior value
    deliveries:tuple
    read_keys:tuple
    def __post_init__(self):
        N=len(self.read_keys)
        if len(self.no_write)!=N or any(not i<j<=N or v<0 for i,R in enumerate(self.no_write)for j,v in R)or any(not 0<=e.end<=N or e.key<0 or e.mass<0 for e in self.deliveries):raise ValueError('old positive delivery ledger')

def credit_compile(docs,ops,reward,*,B=None,route='auto'):
    """Given actual scalar read reward(doc,i,stored_value,op), compile
    signed R[writer_class,read_key,op] exactly. Reward already includes
    old backward f, normalization, and either derivative or a chosen
    finite replacement lower coefficient. No labels assigned to paths.

    Forward latest-write distribution vs reverse adjoint per value/op:
    H_i[y]=1[y_i=y]r_i + Σ_no_write a_ij H_j[y], then deliveries mass H_end.
    Unique latest-write decomposition; general multi-span no-write DAG.
    """
    B=B or Budget();D=tuple(docs);O=tuple(ops);R=defaultdict(F);fw=rev=0
    for d in D:
        N=len(d.read_keys);S=len({(e.key,e.value)for e in d.deliveries});V=len({e.value for e in d.deliveries});Y=len(set(d.read_keys));E=sum(map(len,d.no_write));A=len(d.deliveries)
        fw+=S*(E+N*len(O))+A;rev+=V*len(O)*(N+E*Y)+A*len(O)*Y
    if route=='auto':route='forward'if fw<=rev else'transpose'
    for j,d in enumerate(D):
        N=len(d.read_keys);Dlv=defaultdict(list)
        for e in d.deliveries:Dlv[e.end].append(e)
        if route=='forward':
            H=[defaultdict(F)for _ in range(N+1)]
            for i in range(N):
                for e in Dlv[i]:H[i][e.key,e.value]+=e.mass
                for(x,v),w in H[i].items():
                    for o in O:R[x,d.read_keys[i],o]+=w*F(reward(j,i,v,o));B.charge('forward memory reward')
                    for k,a in d.no_write[i]:H[k][x,v]+=w*a;B.charge('forward no-write propagation')
                H[i].clear();B.retain(sum(map(len,H))+len(R))
        elif route=='transpose':
            V=defaultdict(list)
            for e in d.deliveries:
                if e.end<N:V[e.value].append(e)
            for v,A in V.items():
                for o in O:
                    H=[{}for _ in range(N+1)]
                    for i in reversed(range(N)):
                        Z=defaultdict(F);Z[d.read_keys[i]]+=F(reward(j,i,v,o));B.charge('reverse memory reward')
                        for k,a in d.no_write[i]:
                            for y,z in H[k].items():Z[y]+=a*z;B.charge('reverse no-write adjoint')
                        H[i]={y:z for y,z in Z.items()if z}
                        B.retain(sum(map(len,H))+len(R))
                    for e in A:
                        for y,z in H[e.end].items():R[e.key,y,o]+=e.mass*z;B.charge('delivery adjoint contraction')
        else:raise ValueError('credit route')
    return {k:v for k,v in R.items()if v},dict(route=route,forward_proxy=fw,transpose_proxy=rev,**B.report())

@dataclass(frozen=True)
class Model:
    base:bytes
    writer_schema:bytes
    reader_schema:bytes
    X:int
    Y:int
    rate:F
    programs:tuple # sorted active self-contained typed operation wires, op0 unavailable implicit
    assignment:tuple # physical state 0 discard/empty
    rows:tuple
    @classmethod
    def make(cls,base,writer_schema,reader_schema,X,Y,rate,pool,by_key):
        rate=F(rate);pool=tuple(pool);A=tuple(tuple(r)for r in by_key)
        if X<0 or Y<1 or rate<=0 or len(A)!=X or len(set(pool))!=len(pool)or any(not isinstance(w,bytes)or not w for w in pool)or any(len(r)!=Y or any(type(o)is not int or not 0<=o<=len(pool)for o in r)for r in A):raise ValueError('typed alias operation bank')
        used=tuple(sorted({pool[o-1]for r in A for o in r if o}));I={w:i+1 for i,w in enumerate(used)}
        if not used:return cls(base,writer_schema,reader_schema,X,Y,rate,(),(0,)*X,())
        M={};rows=[];assignment=[]
        for r in A:
            q=tuple(I[pool[o-1]]if o else 0 for o in r)
            if not any(q):assignment.append(0);continue
            if q not in M:M[q]=len(rows)+1;rows.append(q)
            assignment.append(M[q])
        return cls(base,writer_schema,reader_schema,X,Y,rate,used,tuple(assignment),tuple(rows))
    def wire(self):
        if not self.rows:return self.base
        k=len(self.rows);m=len(self.programs)
        return b'MWR1'+field(self.base)+field(self.writer_schema)+field(self.reader_schema)+put(self.X)+put(self.Y)+put(self.rate.numerator)+put(self.rate.denominator)+put(k)+put(m)+b''.join(field(w)for w in self.programs)+pack(self.assignment,k.bit_length())+pack(tuple(o for r in self.rows for o in r),m.bit_length())
    @classmethod
    def read(cls,z,base,writer_schema,reader_schema,X,Y,rate):
        if z==base:return cls.make(base,writer_schema,reader_schema,X,Y,rate,(),((0,)*Y,)*X)
        if z[:4]!=b'MWR1':raise ValueError('memory quotient magic')
        B,p=readfield(z,4);W,p=readfield(z,p);R,p=readfield(z,p);x,p=get(z,p);y,p=get(z,p);u,p=get(z,p);v,p=get(z,p);k,p=get(z,p);m,p=get(z,p)
        if (B,W,R,x,y,F(u,v))!=(base,writer_schema,reader_schema,X,Y,F(rate))or not 1<=k<=X or not m or m>len(z)-p:raise ValueError('memory quotient contract')
        P=[]
        for _ in range(m):w,p=readfield(z,p);P.append(w)
        if P!=sorted(set(P)):raise ValueError('program bank canonical')
        A,p=unpack(z,p,X,k.bit_length());T,p=unpack(z,p,k*Y,m.bit_length());R=((0,)*Y,)+tuple(T[i*Y:(i+1)*Y]for i in range(k))
        if any(i>k for i in A):raise ValueError('writer alias')
        M=cls.make(base,W,reader_schema,X,Y,rate,P,tuple(R[i]for i in A))
        if p!=len(z)or M.wire()!=z:raise ValueError('canonical live memory quotient')
        return M
    def row(self,x):
        return (0,)*self.Y if not self.assignment[x]else self.rows[self.assignment[x]-1]

def lower_rewards(credits,X,Y,ops,beta,U,*,p=None):
    """Fixed-rate additive finite paid raw LOWER from exact/ directed
    positive insertion marks by consumed span and exposure upper.
    credit[x,y,o]=(tuple((l,Dlo),...), Ehi). U dict actual common cap
    for same-state old subpath ratio per len, no novel endpoint support.
    """
    from memory_read_birth import fast_log_lo
    from neutral_lift_birth import inv_ln2_upper
    beta=F(beta);Q=max(U.values());M=sum(sum(d for l,d in D)+beta*E for D,E in credits.values());
    if p is None:p=(64*max(1,int(M)+1)).bit_length()
    inv=inv_ln2_upper(max(1,int(M)+1));C={}
    for key,(D,E)in credits.items():
        C[key]=sum(d/U[l]*fast_log_lo(1+beta*U[l]/(1+beta*Q)**(l-1),p)for l,d in D)-beta*E*inv
    return C

class Fit:
    def __init__(self,base,writer_schema,reader_schema,X,Y,rate,pool,R,B=None):
        self.base=base;self.ws=writer_schema;self.rs=reader_schema;self.X=X;self.Y=Y;self.rate=F(rate);self.pool=tuple(pool);self.O=len(self.pool);self.R={k:F(v)for k,v in R.items()};self.B=B or Budget();self.blockcache={};self.mem={0:{(0,0):(F(0),())}};self.best=None;self.bestscore=F(0);self.metrics=defaultdict(int)
        if type(X)is not int or X<0 or type(Y)is not int or Y<1 or any(not 0<=x<X or not 0<=y<Y or not 1<=o<=self.O for x,y,o in self.R):raise ValueError('finite read reward tensor')
    def score(self,M):
        I={w:i+1 for i,w in enumerate(self.pool)}
        return sum(self.R.get((x,y,I[M.programs[o-1]]),F(0))for x in range(self.X)for y,o in enumerate(M.row(x))if o)
    def realize(self,blocks):
        A=[(0,)*self.Y for _ in range(self.X)]
        for S,r in blocks:
            while S:
                k=S&-S;S^=k;A[k.bit_length()-1]=r
        M=Model.make(self.base,self.ws,self.rs,self.X,self.Y,self.rate,self.pool,A);M=Model.read(M.wire(),self.base,self.ws,self.rs,self.X,self.Y,self.rate)
        raw=self.score(M);q=raw-8*(len(M.wire())-len(self.base));self.B.charge('actual quotient replay',1+self.X*self.Y)
        if q>self.bestscore:self.best=M;self.bestscore=q;self.metrics['strict_accepts']+=1
        return raw,q
    def xs(self,S):
        while S:
            x=S&-S;S^=x;yield x.bit_length()-1
    def row_best(self,S):
        # Strong feasible seed without exponential program masks.
        return tuple(max(range(self.O+1),key=lambda o:sum(self.R.get((x,y,o),0)for x in self.xs(S)))for y in range(self.Y))
    def block(self,S):
        if S in self.blockcache:return self.blockcache[S]
        A={0:(F(0),())}
        for y in range(self.Y):
            Z=[sum(self.R.get((x,y,o),F(0))for x in self.xs(S))for o in range(self.O+1)];Q={}
            for m,(v,r)in A.items():
                for o,z in enumerate(Z):
                    self.B.charge('read row choices');k=m|(1<<(o-1)if o else 0);u=v+z
                    if k not in Q or u>Q[k][0]:Q[k]=u,r+(o,)
            A=Q;self.B.retain(sum(len(x)for x in self.blockcache.values())+sum(len(x)for x in self.mem.values())+len(A))
        # A nonpositive read row dominated by discard, no other latent
        # state use; canonical duplicate collapse only lowers code.
        A={m:v for m,v in A.items()if m and v[0]>0};self.blockcache[S]=A;return A
    def solve(self,S):
        if S in self.mem:return self.mem[S]
        a=S&-S;Q=dict(self.solve(S^a));V=S
        while V:
            if V&a:
                R=self.block(V)
                if R:
                    for(k,m),(q,A)in self.solve(S^V).items():
                        for t,(r,row)in R.items():
                            self.B.charge('memory partition joins');s=(k+1,m|t);z=q+r
                            if s not in Q or z>Q[s][0]:Q[s]=z,A+((V,row),)
                self.B.retain(sum(len(x)for x in self.blockcache.values())+sum(len(x)for x in self.mem.values())+len(Q))
            V=(V-1)&S
        self.mem[S]=Q;return Q
    def run(self):
        full=(1<<self.X)-1;complete=True;reason=None
        upper=sum(max(F(0),*(self.R.get((x,y,o),F(0))for o in range(1,self.O+1)))for x in range(self.X)for y in range(self.Y))if self.O else F(0)
        try:
            if full and self.O:
                self.realize(((full,self.row_best(full)),))
                self.realize(tuple((1<<x,self.row_best(1<<x))for x in range(self.X)))
                Q=self.solve(full)
                for (k,m),(v,A)in Q.items():
                    raw,q=self.realize(A)
                    if raw!=v:raise AssertionError('canonical reward replay')
        except Refuse as e:complete=False;reason=str(e)
        return self.best,self.bestscore,dict(complete=complete,reason=reason,upper=self.bestscore if complete else upper,partition_states=sum(map(len,self.mem.values())),block_states=sum(map(len,self.blockcache.values())),**self.metrics,**self.B.report())

