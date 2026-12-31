"""DRK1: shared causal query/donor role-dependent key programs.
Role is an input bit to an otherwise ordinary paid executable decision
tree. Arbitrary shared aliases and inactive outputs; no known roles beyond
whether evaluating query or donor. Exact same normalized multi-head
search, no copied optimizer.
"""
from donor_key_multi import *

@dataclass(frozen=True)
class Role:
    def wire(self):return b'\3'
ROLE=Role()
def role_key(t,w,i,role):
    while type(t)is not int:
        p=t[0];t=t[2 if (role if p==ROLE else p.at(w,i))else 1]
    return t
def role_wire(t):
    C={}
    def go(x):
        if type(x)is int:
            if x==-1:return b'\0'
            if x<0:raise ValueError('label')
            if x in C:return b'\2'+put(C[x])
            C[x]=len(C);return b'\1'
        p,a,b=x
        if not(p==ROLE or isinstance(p,Predicate)):raise ValueError('role predicate')
        return b'\3'+p.wire()+go(a)+go(b)
    return go(t)
def role_read(z,p=0):
    n=0
    def go(p):
        nonlocal n
        if p>=len(z):raise ValueError('role tree extent')
        t=z[p];p+=1
        if t==0:return -1,p
        if t==1:n+=1;return n-1,p
        if t==2:
            i,p=get(z,p)
            if i>=n:raise ValueError('forward alias')
            return i,p
        if t!=3 or p>=len(z):raise ValueError('role tree tag')
        if z[p]==3:q=ROLE;p+=1
        else:q,p=Predicate.read(z,p)
        a,p=go(p);b,p=go(p);return(q,a,b),p
    return go(p)
def role_canonical(t):
    z=role_wire(t);x,p=role_read(z)
    assert p==len(z)
    return x

@dataclass(frozen=True)
class RoleModel:
    old:Model
    heads:tuple
    def __post_init__(self):
        if not self.heads or any(type(u)is not int or u<1 or t!=role_canonical(t)for u,t in self.heads):raise ValueError('role model')
    @property
    def base(self):return self.old.base
    @property
    def K(self):return self.old.K
    @property
    def g(self):return self.old.g
    @property
    def gate(self):return self.old.gate
    def wire(self):return b'DRK1'+field(self.old.wire())+put(len(self.heads))+b''.join(put(u)+role_wire(t)for u,t in self.heads)
    @classmethod
    def read(cls,z,old):
        if z[:4]!=b'DRK1':raise ValueError('role magic')
        B,p=readfield(z,4)
        if B!=old.wire():raise ValueError('frozen reference model')
        n,p=get(z,p);Q=[]
        for _ in range(n):u,p=get(z,p);t,p=role_read(z,p);Q.append((u,t))
        X=cls(old,tuple(Q))
        if p!=len(z)or X.wire()!=z:raise ValueError('canonical role wire')
        return X
    def weight(self,w,i,p):
        return self.old.weight(w,i,p)+sum(u for u,t in self.heads if(q:=role_key(t,w,i,0))>=0 and role_key(t,w,p,1)==q)

class RoleSplitter:
    def __init__(self,L):
        m=len(L.profiles);self.full=(1<<(2*m))-1
        self.menu=L.menu+(ROLE,);self.masks=tuple(q|(q<<m)for q in L.masks)+(L.full<<m,)
    def splits(self,region):
        C={}
        for x,p in zip(self.masks,self.menu):
            r=x&region
            if not r or r==region:continue
            q=C.get(r)
            if q is None or (len(p.wire()),p.wire())<(len(q.wire()),q.wire()):C[r]=p
        return tuple((region^r,r,p)for r,p in sorted(C.items()))

def role_scenario(P,q,m):
    # Unknown query label may be inactive, a new class, or any existing
    # class. Mandatory/optional DONOR profiles only; unlike same-map
    # equality, query profile need not be a matching donor.
    C={};W=0
    for p,c in enumerate(P.labels[m:]):
        if c==-2:W|=1<<p
        elif c>=0:C[c]=C.get(c,0)|(1<<p)
    x=P.labels[q]
    if x==-1:return (0,),0,True
    if x>=0:return(C.get(x,0),),W,False
    return(0,)+tuple(C.values()),W,True

class RoleRep:
    def __init__(self,L):
        self.L=L;self.m=len(L.profiles);self.count=2*self.m;self.splitter=RoleSplitter(L);self.full=self.splitter.full
    def header(self,n):return 4+len(field(self.L.old.wire()))+ul(n)
    def labels(self,t):
        C=[{},{}]
        for D in self.L.D:
            for i,p in enumerate(D.pr):
                for role in (0,1):
                    v=role_key(t,D.w,i,role)
                    if p in C[role]and C[role][p]!=v:raise ValueError('outside role profile quotient')
                    C[role][p]=v
        return tuple(C[r][i]for r in (0,1)for i in range(self.m))
    def raw(self,Q):return multi_raw(self.L,Q,role=True)
    def bound(self,P,cap,charged,stats):
        return multi_bound(self.L,P,cap,charged,stats,header=self.header(len(P)),scenario=lambda p,q:role_scenario(p,q,self.m))
    def make(self,P):
        X=[]
        for p in P:
            t,k=role_read(p.prefix);assert k==len(p.prefix)and self.labels(t)==p.labels
            X.append((p.lo,t))
        M=RoleModel(self.L.old,tuple(X))
        return RoleModel.read(M.wire(),self.L.old)
    def admitted(self,M):
        if not isinstance(M,RoleModel)or M.old!=self.L.old:raise ValueError('role incumbent')
        def check(t):
            if type(t)is not int:
                if t[0]not in self.splitter.menu:raise ValueError('role menu')
                check(t[1]);check(t[2])
        R=[]
        for u,t in M.heads:check(t);R.append((u,self.labels(t)))
        return tuple(R)

def fit_role(L,**kw):return fit_multi(L,representation=RoleRep(L),**kw)

def equality_rectangle(query,donor):
    """Boolean decision-tree masks with 0 active / -1 inactive. Role
    composition shares key label 0; arbitrary finite positive integer
    directional kernel is sum of these rectangles plus uniform reserve.
    """
    return role_canonical((ROLE,query,donor))
