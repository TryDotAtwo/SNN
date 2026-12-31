"""Contextual low-bit discrete latent operand attention, complete proper class law.
General exact finite semantic join/fallback. Supplied arithmetic examples are not learned operations.
"""
from fractions import Fraction as F
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from math import prod

def plus(D,k,v):D[k]=D.get(k,F(0))+v
def powers(k):return F(2)**k
def zadd(a,b):return tuple(x+y for x,y in zip(a,b))
def polynomial(A,t):
    return sum((v*prod(x**k for x,k in zip(t,z))for z,v in A.items()),F(0))
def conv(A,B):
    D={}
    for a,v in A.items():
        for b,w in B.items():plus(D,zadd(a,b),v*w)
    return D
def poladd(A,B):
    A=dict(A)
    for z,v in B.items():plus(A,z,v)
    return A

@dataclass(frozen=True)
class Operand:
    value:object
    features:frozenset

@dataclass(frozen=True)
class Op:
    name:bytes
    run:object
    arity:int
    # For binary exact target join. Return left value -> right matching set rule.
    # Each optional fast method must certify exact same semantic law.
    inverse:object=None
    invalid_pairs:object=None

@dataclass(frozen=True)
class Branch:
    op:Op
    ticket:int
    # Per-role list of (causal raw feature bytes, shared parameter index).
    roles:tuple
    def __post_init__(self):
        assert self.ticket>0 and len(self.roles)==self.op.arity and self.op.arity>0

def role_group(operands,rules,theta,edited):
    """Joint key: actual supplied value and multiplicity of each tied parameter.
    Equal-valued operands only merge after retaining all tied uses."""
    pos={j:i for i,j in enumerate(edited)};G={}
    for o in operands:
        e=0;m=[0]*len(edited)
        for f,j in rules:
            assert 0<=j<len(theta)
            if f in o.features:
                e+=theta[j]
                if j in pos:m[pos[j]]+=1
        A=G.setdefault(o.value,{})
        plus(A,tuple(m),powers(e))
    return G

def total(G):
    A={}
    for P in G.values():A=poladd(A,P)
    return A

@dataclass
class Profile:
    # H valid target atom polynomial; I invalid -> same proper base;
    # each T_j is independent role denominator before optional tied edit.
    H:dict
    I:dict
    T:tuple
    work:dict
    def prob(self,t,b):
        D=prod(polynomial(v,t)for v in self.T)
        if D==0:return b
        return (polynomial(self.H,t)+b*polynomial(self.I,t))/D

def direct_profile(G,run,y):
    H={};I={};n=0
    for zz in product(*(g.items()for g in G)):
        v=tuple(z[0]for z in zz);a=zz[0][1]
        for _,p in zz[1:]:a=conv(a,p)
        s=run(*v);n+=1
        if s is None:I=poladd(I,a)
        elif s==y:H=poladd(H,a)
    return H,I,n

def profile(branch,operands,theta,edited,y):
    """Exact target event and explicit invalid mass, no target routing.
    Only optional inverse/invalid algorithms avoid semantic pair enumeration."""
    assert len(set(edited))==len(edited)
    G=[role_group(operands,rules,theta,edited)for rules in branch.roles]
    T=tuple(map(total,G));op=branch.op
    if op.arity==2 and op.inverse is not None and op.invalid_pairs is not None:
        a,b=G;H={};hits=0
        # None => match all right values; otherwise finite exact possible right list.
        for x,p in a.items():
            ys=op.inverse(x,y,b.keys())
            if ys is None:
                H=poladd(H,conv(p,T[1]));hits+=1
            else:
                for z in ys:
                    if z in b:H=poladd(H,conv(p,b[z]));hits+=1
        I,work=op.invalid_pairs(a,b,T)
        return Profile(H,I,T,{'kind':'inverse+invalid','hit_groups':hits,'invalid_work':work,'actual_grouped_pairs':len(a)*len(b)})
    H,I,n=direct_profile(G,op.run,y)
    return Profile(H,I,T,{'kind':'grouped-exact-fallback','pairs':n})

class Model:
    """A finite positive mixture of causal operand sources and a proper background.
    Query-only extractor supplies operands with causal features; no observed target data in branches.
    All-use arbitrary tied dyadic coordinate/multicoordinate edits are exact on compiled profiles."""
    def __init__(self,theta,branches,base_ticket):
        assert isinstance(base_ticket,int) and base_ticket>0
        assert all(isinstance(x,int)for x in theta)
        self.theta=tuple(theta);self.branches=tuple(branches);self.base_ticket=base_ticket
        self.D=self.base_ticket+sum(B.ticket for B in branches)
        assert all(0<=j<len(theta)for B in branches for R in B.roles for f,j in R)
    def target_profiles(self,operands,edited,y):
        return tuple(profile(B,operands,self.theta,edited,y)for B in self.branches)
    def target_prob(self,P,delta,b):
        t=tuple(powers(x)for x in delta)
        return (self.base_ticket*b+sum(B.ticket*V.prob(t,b)for B,V in zip(self.branches,P)))/self.D
    def replace(self,edited,delta):
        a=list(self.theta)
        for j,k in zip(edited,delta):a[j]+=k
        return Model(a,self.branches,self.base_ticket)
    def components(self,operands):
        """Exact input-only law beta*proper base + finite native class atoms.
        May cost product of distinct values in all roles; no generic linear MAP claim."""
        D={};b=F(self.base_ticket,self.D)
        for B in self.branches:
            G=[role_group(operands,R,self.theta,())for R in B.roles]
            V=[{x:next(iter(p.values()))for x,p in A.items()}for A in G]
            den=prod(sum(A.values(),F(0))for A in V);g=F(B.ticket,self.D)
            if not den:b+=g;continue
            for Z in product(*(A.items()for A in V)):
                p=g*prod(z[1]for z in Z)/den;y=B.op.run(*(z[0]for z in Z))
                if y is None:b+=p
                else:plus(D,y,p)
        assert b+sum(D.values(),F(0))==1
        return b,D
    def mode(self,operands,base_mode,base_prob):
        b,D=self.components(operands)
        return min(set(D)|{base_mode},key=lambda y:(-(b*base_prob(y)+D.get(y,F(0))),y))
    def wire(self):
        # Fixed op ABI ID, feature bytes and shared parameter refs; no free tables.
        def uv(n):
            assert n>=0;a=bytearray()
            while n>=128:a.append((n&127)|128);n>>=7
            a.append(n);return bytes(a)
        def field(s):return uv(len(s))+s
        def zz(n):return uv(2*n if n>=0 else -2*n-1)
        s=bytearray(b'RAM1'+uv(len(self.theta))+b''.join(map(zz,self.theta))+uv(self.base_ticket)+uv(len(self.branches)))
        for B in self.branches:
            s+=field(B.op.name)+uv(B.ticket)+uv(len(B.roles))
            for R in B.roles:
                s+=uv(len(R))
                for f,j in R:s+=field(f)+uv(j)
        return bytes(s)
    @classmethod
    def unpack(cls,w,ops,parameter_cap=None):
        """Fixed known operation library; exact bytes and all feature-sharing descriptors persisted."""
        i=0
        def take(n):
            nonlocal i
            assert n>=0 and i+n<=len(w);s=w[i:i+n];i+=n;return s
        def u():
            n=0;k=0
            while True:
                a=take(1)[0];n|=(a&127)<<k
                if a<128:return n
                k+=7
        def z():
            x=u();return x//2 if not x%2 else -(x//2)-1
        assert take(4)==b'RAM1'
        Q=u()
        if parameter_cap is not None:assert Q<=parameter_cap
        theta=[z()for _ in range(Q)];b=u();B=[]
        for _ in range(u()):
            op=ops[take(u())];t=u();R=[]
            for _ in range(u()):R.append(tuple((take(u()),u())for _ in range(u())))
            B.append(Branch(op,t,tuple(R)))
        assert i==len(w);M=cls(theta,B,b);assert M.wire()==w;return M

def choose_edit(M,observations,edited,deltas):
    """Bounded exact coordinate/grid block search. Joint all-use edit, actual complete wire.
    observations=(causal operands, observed semantic class, positive frozen base mass).
    Returns unchanged incumbent unless price strictly improves, no global optimum."""
    observations=tuple(observations);P=[(M.target_profiles(O,edited,y),b)for O,y,b in observations]
    old=prod(M.target_prob(A,[0]*len(edited),b)for A,b in P)/(1<<(8*len(M.wire())))
    best=old;N=M;chosen=tuple(0 for _ in edited)
    for d in deltas:
        d=tuple(d);assert len(d)==len(edited)
        Z=M.replace(edited,d)
        score=prod(M.target_prob(A,d,b)for A,b in P)/(1<<(8*len(Z.wire())))
        if score>best:best=score;N=Z;chosen=d
    return N,chosen,best/old

# A supplied exact rational arithmetic ABI for validation only. Not a learned arithmetic primitive.
# Values are finite decimal rationals. Semantic output is a finite decimal Fraction or invalid.
def finite_decimal(x):
    d=x.denominator
    while d%2==0:d//=2
    while d%5==0:d//=5
    return d==1
def division(x,y):
    if not y:return None
    a=x/y;return a if finite_decimal(a)else None

def inv_mul(x,y,keys):
    if not x:return None if y==0 else ()
    return (y/x,)
def inv_div(x,y,keys):
    if not finite_decimal(y):return ()
    if y==0:return tuple(v for v in keys if v!=0) if x==0 else ()
    v=x/y;return (v,)if v else ()
def no_invalid(a,b,T):return {},0

def division_invalid(a,b,T):
    # General exact grouped scan: none lost for nondecimal quotients or division by zero.
    I={};n=0
    for x,p in a.items():
        for y,q in b.items():
            n+=1
            if division(x,y)is None:I=poladd(I,conv(p,q))
    return I,n

def arithmetic():
    # Inverse division excludes right zero; invalid quotient mass remains exact grouped scan.
    # All inputs and compared targets in these examples are finite decimal rationals.
    return {b'+':Op(b'+',lambda x,y:x+y,2,lambda x,y,K:(y-x,),no_invalid),
            b'-':Op(b'-',lambda x,y:x-y,2,lambda x,y,K:(x-y,),no_invalid),
            b'*':Op(b'*',lambda x,y:x*y,2,inv_mul,no_invalid),
            b'/':Op(b'/',division,2,inv_div,division_invalid)}

def selftest():
    import random
    rng=random.Random(441);ops=arithmetic();K=0
    for trial in range(80):
        O=[Operand(F(rng.randrange(-4,5),rng.choice([1,2,5])),frozenset(f for f in (b'a',b'b',b'c')if rng.randrange(2)))for _ in range(rng.randrange(0,7))]
        theta=[rng.randrange(-3,4)for _ in range(3)]
        B=[Branch(op,1+i,(((b'a',0),(b'b',1)),((b'a',1),(b'c',0),(b'b',2))))for i,op in enumerate(ops.values())]
        M=Model(theta,B,3);N=Model.unpack(M.wire(),ops);assert N.wire()==M.wire()
        y=F(rng.randrange(-6,7));b=F(1,37);P=M.target_profiles(O,(0,1,2),y)
        for d in product(range(-1,2),repeat=3):
            Z=M.replace((0,1,2),d);beta,D=Z.components(O)
            ref=beta*b+D.get(y,F(0))
            assert M.target_prob(P,d,b)==ref;K+=1
        # Table profile vs direct grouped on baseline values, including duplicate operands.
        for V,Br in zip(P,B):
            G=[role_group(O,R,M.theta,(0,1,2))for R in Br.roles]
            H,I,n=direct_profile(G,Br.op.run,y);assert H==V.H and I==V.I;K+=1
    # Actual complete wire price and strict accepted tied feature edit on constructed evidence.
    O=[Operand(F(2),frozenset((b'a',))),Operand(F(3),frozenset((b'b',)))]
    B=[Branch(ops[b'-'],10,(((b'a',0),),((b'b',0),)))]
    M=Model([0],B,1);X=[(O,F(-1),F(1,50))]*30
    Z,d,gain=choose_edit(M,X,(0,),[(i,)for i in range(-4,5)])
    assert d!=(0,) and gain>1
    return {'checks':K,'paid_tied_edit':d,'wire_bytes':len(Z.wire())}
if __name__=='__main__':print(selftest())
