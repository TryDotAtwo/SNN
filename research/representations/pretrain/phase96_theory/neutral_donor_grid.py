"""NGD1 neutral expandable, role-key indexed donor weight bank.
Actual sparse default is t0=s-1; all unmentioned pair cells are covered,
including BOS/inactive label values. No FIT-only default or free support.
The neutral law is exactly the old donor law on ALL histories.
"""
from donor_role_key import *

def domain(t,role):
    if type(t)is int:return {t}
    p,a,b=t
    return domain(b if role else a,role)if p==ROLE else domain(a,role)|domain(b,role)

@dataclass(frozen=True)
class Grid:
    old:Model
    s:int
    tree:object
    changes:tuple=() # sorted (flat cell id, integer ticket != s-1)
    def __post_init__(self):
        if type(self.s)is not int or self.s<2 or self.tree!=role_canonical(self.tree)or self.changes!=tuple(sorted(set(self.changes)))or len({i for i,v in self.changes})!=len(self.changes)or any(type(i)is not int or type(v)is not int or not 0<=i<self.size or v<0 or v==self.default for i,v in self.changes):raise ValueError('neutral grid')
    @property
    def default(self):return self.s-1
    @property
    def queries(self):return tuple(sorted(domain(self.tree,0)))
    @property
    def donors(self):return tuple(sorted(domain(self.tree,1)))
    @property
    def size(self):return len(self.queries)*len(self.donors)
    @property
    def g(self):return self.old.g
    @property
    def K(self):return self.old.K
    @property
    def base(self):return self.old.base
    def cell(self,q,k):return self.queries.index(q)*len(self.donors)+self.donors.index(k)
    def tickets(self,i):return dict(self.changes).get(i,self.default)
    def replace(self,Q):
        C=dict(self.changes)
        for i,v in Q.items():
            if not 0<=i<self.size or type(v)is not int or v<0:raise ValueError('grid edit')
            if v==self.default:C.pop(i,None)
            else:C[i]=v
        return Grid(self.old,self.s,self.tree,tuple(sorted(C.items())))
    def prefix(self):return b'NGD1'+field(self.old.wire())+put(self.s)+field(role_wire(self.tree))
    def price(self,mode):
        p=len(self.prefix())+1;t=self.default
        if mode==0:return p+ul(len(self.changes))+sum(ul(i)+ul(v)for i,v in self.changes)
        if mode==1:return p+self.size*ul(t)+sum(ul(v)-ul(t)for i,v in self.changes)
        raise ValueError('grid row mode')
    def wire(self):
        # Dense materialization only if actual shorter or tied; sparse tie
        # wins since mode0 byte is lexicographically smaller.
        b=self.prefix()
        if self.price(0)<=self.price(1):z=b+b'\0'+put(len(self.changes))+b''.join(put(i)+put(v)for i,v in self.changes)
        else:
            C=dict(self.changes);z=b+b'\1'+b''.join(put(C.get(i,self.default))for i in range(self.size))
        assert len(z)==min(self.price(0),self.price(1))
        return z
    @classmethod
    def read(cls,z,old):
        if z[:4]!=b'NGD1':raise ValueError('grid magic')
        a,p=readfield(z,4)
        if a!=old.wire():raise ValueError('frozen old model')
        s,p=get(z,p);b,p=readfield(z,p);t,j=role_read(b)
        if j!=len(b)or p>=len(z):raise ValueError('grid tree extent')
        M=cls(old,s,t);tag=z[p];p+=1;C=[]
        if tag==0:
            n,p=get(z,p)
            if 2*n>len(z)-p:raise ValueError('sparse extent')
            for _ in range(n):i,p=get(z,p);v,p=get(z,p);C.append((i,v))
        elif tag==1:
            if M.size>len(z)-p:raise ValueError('dense extent')
            for i in range(M.size):
                v,p=get(z,p)
                if v!=M.default:C.append((i,v))
        else:raise ValueError('grid mode')
        X=cls(old,s,t,tuple(C))
        if p!=len(z)or X.wire()!=z:raise ValueError('canonical physical grid')
        return X
    def weight(self,w,i,p):
        q=role_key(self.tree,w,i,0);k=role_key(self.tree,w,p,1);t=self.tickets(self.cell(q,k))
        return 1+self.s*(self.old.weight(w,i,p)-1)+t

@dataclass
class Marks:
    # Every count is joint old posterior mass, not per-onset normalization.
    launch:tuple
    grid:dict
    uniform:F
    old:tuple
    donor_total:F

class Plan:
    def __init__(self,L,s,tree):
        self.L=L;self.B=L.B;self.neutral=Grid(L.old,s,role_canonical(tree));self.s=s
        R=RoleRep(L);V=R.labels(self.neutral.tree);m=len(L.profiles)
        A={x:i for i,x in enumerate(self.neutral.queries)};D={x:i for i,x in enumerate(self.neutral.donors)}
        self.q=tuple(A[x]for x in V[:m]);self.k=tuple(D[x]for x in V[m:]);self.nk=len(D)
        self.occ=[]
        for a in L.D:
            O=defaultdict(Occ)
            for i,p in enumerate(a.pr):O[self.k[p]].append(i)
            self.occ.append(O)
        self.B.retain(sum(len(v)for v in self.occ)+sum(a.n for a in L.D))
    def check(self,X):
        if X.old!=self.neutral.old or X.s!=self.s or X.tree!=self.neutral.tree:raise ValueError('different structure')
    def cell(self,q,p):return q*self.nk+self.k[p]
    def count(self,j,i,k):
        o=self.occ[j].get(k)
        return o.count(i,self.L.old.K)if o else 0
    def index(self,X):
        self.check(X);C=dict(X.changes);Q=defaultdict(list)
        for c,v in C.items():q,k=divmod(c,self.nk);Q[q].append((k,v-X.default))
        return C,Q
    def denominator(self,j,i,Q):
        D=self.L.D[j];q=self.q[D.pr[i]]
        return self.s*D.den[i]+sum(v*self.count(j,i,k)for k,v in Q.get(q,()))
    def rows(self,X,j,C,Q):
        D=self.L.D[j];V=[]
        for i,R in enumerate(D.rows):
            q=self.q[D.pr[i]];d=self.denominator(j,i,Q);H=[]
            if i and d<=0:raise ArithmeticError('positive reserve')
            for a,p,w,k,v in R:
                c=self.cell(q,p);t=C.get(c,X.default);z=1+self.s*(w-1)+t
                assert z>=1
                H.append((a,c,w,k,v,z,t))
            V.append((d,tuple(H)))
            self.B.charge('grid rows',1+len(R)+len(Q.get(q,())))
        return tuple(V)
    def suffix(self,X,j,C,Q):
        D=self.L.D[j];R=self.rows(X,j,C,Q);V=[F(0)]*(D.n+1);V[-1]=F(1);g=D.old.g
        for i in reversed(range(D.n)):
            if not i:V[i]=V[i+1];continue
            d,H=R[i];V[i]=(1-g)*V[i+1]+g*sum((v*z*V[k]for a,c,w,k,v,z,t in H),F(0))/d
        return R,V
    def raw(self,X):
        C,Q=self.index(X);B=Counter()
        for j,D in enumerate(self.L.D):atom(B,self.suffix(X,j,C,Q)[1][0],D.weight)
        return B
    def posterior(self,X):
        C,Q=self.index(X);H=Counter();U=F(0);O=[F(0)]*len(X.old.heads);Launch=[];total=F(0)
        for j,D in enumerate(self.L.D):
            R,V=self.suffix(X,j,C,Q);A=[F(0)]*(D.n+1);A[0]=F(1);g=D.old.g;L=[]
            for i,(d,T)in enumerate(R):
                if not i:A[i+1]+=A[i];L.append(F(0));continue
                A[i+1]+=A[i]*(1-g);m=F(0)
                for a,c,w,k,v,z,t in T:
                    e=A[i]*g*v/d;A[k]+=e*z
                    h=e*V[k]*D.weight/V[0] # posterior PER UNIT of weight
                    H[c]+=h*t;U+=h;m+=h*z
                    p,keys=D.desc[a]
                    for r,((u,_),x,y)in enumerate(zip(X.old.heads,D.H[i],keys)):
                        if x>=0 and x==y:O[r]+=h*X.s*u
                    self.B.charge('grid latent component credit',1+len(O))
                L.append(m);total+=m
            assert A[-1]==V[0];Launch.append(tuple(L))
        assert sum(H.values())+U+sum(O)==total
        return Marks(tuple(Launch),H,U,tuple(O),total)
    def auxiliary(self,X,Y,marks):
        # Q(Y)-Q(X) on full component-augmented old posterior. For a
        # deleted positive-mark component, the bound is -infinity (None).
        C,A=self.index(X);D,B=self.index(Y);R=Counter()
        for c,m in marks.grid.items():
            if not m:continue
            x=C.get(c,X.default);y=D.get(c,Y.default)
            assert x>0
            if not y:return None
            atom(R,F(y,x),m)
        for j,Q in enumerate(marks.launch):
            for i,m in enumerate(Q):
                if m:
                    a=self.denominator(j,i,A);b=self.denominator(j,i,B)
                    atom(R,F(a,b),m)
        return R

def neutral_credits(P,cells):
    """Exact first-order raw contrast (natural logarithm per unit of a
    perturbation of OLD donor weight), independent of neutral scale.
    Sparse caller-offered cells; no complete Cartesian credit ledger."""
    cells=set(cells)
    if any(not 0<=c<P.neutral.size for c in cells):raise ValueError('cell menu')
    A=Counter();B=Counter();G=defaultdict(list)
    for c in cells:q,k=divmod(c,P.nk);G[q].append((c,k))
    for j,(D,R)in enumerate(zip(P.L.D,P.L.posterior())):
        for i,(m,C)in enumerate(R):
            if not i or not m:continue
            q=P.q[D.pr[i]]
            for (p,w),v in C:
                c=P.cell(q,p)
                if c in cells:A[c]+=v/w
            for c,k in G[q]:B[c]+=m*F(P.count(j,i,k),D.den[i])
            P.B.charge('neutral direction credit',len(C)+len(G[q])+1)
    return {c:(A[c],B[c])for c in sorted(cells)}

def certified_scale(credits,direction=None):
    """Sufficient minimal integer scale from analytic unit-step lower.
    If gradient G>0, choose s with s-1 or s-2>A/(2G); simultaneous
    signed edits have strictly positive unpriced Q (not necessarily paid).
    No invented rate or scale. Return natural-log lower, also conservative
    bit lower because ln2<1. Zero first-order -> no certificate.
    """
    D={c:(1 if a>b else -1)for c,(a,b)in credits.items()if a!=b}if direction is None else dict(direction)
    if not D or any(c not in credits or v not in(-1,1)for c,v in D.items()):return None
    G=sum(v*(credits[c][0]-credits[c][1])for c,v in D.items())
    if G<=0:return None
    A=sum(credits[c][0]for c in D);k=2 if -1 in D.values()else 1
    s=k+1+int(A//(2*G))
    assert s>=2
    lower=G/s-A/(2*s*(s-k))
    assert lower>0
    return s,D,lower
