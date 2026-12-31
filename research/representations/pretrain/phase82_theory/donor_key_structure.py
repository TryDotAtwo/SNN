"""Causal donor attention with learned executable shared key trees.
Actual DKT1 code: positive uniform reserve and optional weighted equality
of causal key outputs. Active leaf labels may be shared across any regions;
inactive key never matches, including with another inactive key.

Training preparation only consumes raw externally censored reset strings
and causal base probabilities. No answer, boundary or donor supervision.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from bisect import bisect_right
from math import gcd,lcm
from time import perf_counter
from operator_syntax import put,get,field,readfield
from certified_log_accumulation import log2_bounds
from gcd_product_compare import compare as int_compare

class Refuse(RuntimeError):pass
class Budget:
    def __init__(self,work=None,records=None,deadline=float('inf')):
        self.work_cap=work;self.records_cap=records;self.deadline=deadline
        self.work=Counter();self.total=0;self.peak=0
    def charge(self,name,n=1):
        if perf_counter()>=self.deadline or (self.work_cap is not None and self.total+n>self.work_cap):raise Refuse('named work/deadline')
        self.total+=n;self.work[name]+=n
    def retain(self,n):
        if self.records_cap is not None and n>self.records_cap:raise Refuse('named records')
        self.peak=max(self.peak,n)
    def report(self):return dict(work=self.total,by_kind=dict(self.work),peak_records=self.peak)

def ul(x):return len(put(x))
def bits(mask):
    while mask:
        z=mask&-mask;yield z.bit_length()-1;mask^=z

@dataclass(frozen=True,order=True)
class Predicate:
    op:int
    a:int
    b:int
    def __post_init__(self):
        if self.a<1 or not ((self.op==0 and 0<=self.b<=256)or(self.op==1 and self.a<self.b)or(self.op==2 and 0<=self.b<8)):raise ValueError('causal predicate')
    def at(self,w,i=None):
        if i is None:i=len(w)
        a=w[i-self.a]if i>=self.a else 256
        if self.op==0:return a==self.b
        if self.op==1:return a==(w[i-self.b]if i>=self.b else 256)
        return a!=256 and bool(a&(1<<self.b))
    def wire(self):return bytes((self.op,))+put(self.a)+put(self.b)
    @classmethod
    def read(cls,z,p):
        if p>=len(z):raise ValueError('predicate extent')
        op=z[p];a,p=get(z,p+1);b,p=get(z,p);return cls(op,a,b),p

# Tree = integer leaf (-1 inactive; >=0 active label) or (predicate,false,true).
def tree_wire(x):
    seen={}
    def go(t):
        if type(t)is int:
            if t==-1:return b'\0'
            if t<0:raise ValueError('leaf')
            if t in seen:return b'\2'+put(seen[t])
            seen[t]=len(seen);return b'\1'
        if len(t)!=3 or not isinstance(t[0],Predicate):raise ValueError('split')
        return b'\3'+t[0].wire()+go(t[1])+go(t[2])
    return go(x)
def read_tree(z,p=0):
    m=0
    def go(p):
        nonlocal m
        if p>=len(z):raise ValueError('tree extent')
        t=z[p];p+=1
        if t==0:return -1,p
        if t==1:m+=1;return m-1,p
        if t==2:
            j,p=get(z,p)
            if j>=m:raise ValueError('forward class alias')
            return j,p
        if t!=3:raise ValueError('tree tag')
        q,p=Predicate.read(z,p);a,p=go(p);b,p=go(p);return(q,a,b),p
    return go(p)
def canonical_tree(t):
    z=tree_wire(t);q,p=read_tree(z)
    assert p==len(z)
    return q
def key(t,w,i=None):
    while type(t)is not int:t=t[2 if t[0].at(w,i)else 1]
    return t

@dataclass(frozen=True)
class Model:
    base:bytes
    K:int
    gate:tuple
    heads:tuple=() # ((positive integer score ticket, canonical key tree),...)
    def __post_init__(self):
        a,b=self.gate
        if not isinstance(self.base,bytes)or self.K<1 or a<1 or b<1 or gcd(a,b)!=1 or any(type(u)is not int or u<1 or t!=canonical_tree(t)for u,t in self.heads):raise ValueError('model')
    def wire(self):
        return b'DKT1'+field(self.base)+put(self.K)+b''.join(map(put,self.gate))+put(len(self.heads))+b''.join(put(u)+tree_wire(t)for u,t in self.heads)
    @classmethod
    def read(cls,z,base=None):
        if z[:4]!=b'DKT1':raise ValueError('magic')
        B,p=readfield(z,4);K,p=get(z,p);a,p=get(z,p);b,p=get(z,p);m,p=get(z,p)
        H=[]
        for _ in range(m):u,p=get(z,p);t,p=read_tree(z,p);H.append((u,t))
        M=cls(B,K,(a,b),tuple(H))
        if p!=len(z)or M.wire()!=z or(base is not None and B!=base):raise ValueError('canonical DKT1')
        return M
    def add(self,u,t):return Model(self.base,self.K,self.gate,self.heads+((u,canonical_tree(t)),))
    def weight(self,w,i,p):
        return 1+sum(u for u,t in self.heads if (q:=key(t,w,i))>=0 and key(t,w,p)==q)
    @property
    def g(self):return F(self.gate[1],sum(self.gate))
    @property
    def fixed_add_fee(self):
        return len(self.wire())+ul(len(self.heads)+1)-ul(len(self.heads))

# Exact rational exponent log-product bags, including nonintegral posterior weights.
# Directed logs first; gcd comparison only on unresolved strict/tie cases.
def atom(B,q,m=1):
    q=F(q);m=F(m)
    if q<=0:raise ValueError('positive atom')
    if q.numerator>1:B[q.numerator]+=m
    if q.denominator>1:B[q.denominator]-=m
def bag_add(*A):
    R=Counter()
    for a in A:
        for k,v in a.items():R[k]+=v
    return Counter({k:v for k,v in R.items()if v and k>1})
def minus(A):return Counter({k:-v for k,v in A.items()if v})
def fee(B,n):
    R=B.copy();R[2]-=8*n;return R
def enclosure(B,p=16):
    S=1<<p;l=u=F(0)
    for k,m in B.items():
        if not m or k==1:continue
        a,b=log2_bounds(k,p);l+=m*(a if m>0 else b);u+=m*(b if m>0 else a)
    return l/S,u/S
def cmp(A,B,budget=None):
    if budget:budget.charge('log comparisons',len(A)+len(B)+1)
    R=bag_add(A,minus(B))
    if not R:return 0
    # Resolution chosen from total absolute exponent mass for <1/8 bit
    # enclosure width, not a model-dependent heuristic.
    W=sum(abs(v)for v in R.values());p=max(0,(8*W.numerator//W.denominator).bit_length())
    l,u=enclosure(R,p)
    if l>0:return 1
    if u<0:return -1
    d=lcm(*(F(v).denominator for v in R.values()))
    a=tuple((k,int(v*d))for k,v in R.items())
    s,_=int_compare(a,(),deadline=None if budget is None else budget.deadline)
    if s is None:raise Refuse('exact score comparison unresolved')
    return s

def actual_offers(docs,menu=None,budget=None):
    """All distinct nonconstant observed truth columns in declared byte lag,
    lag-equality, bit-read grammar. Lags > max prefix supply BOS only;
    max+1 is enough also for cheaper lag-to-BOS equality. FIT quotient."""
    B=budget or Budget();N=sum(map(len,docs));L=max(map(len,docs),default=0)-1
    if menu is None:
        def gen():
            for a in range(1,L+2):
                B.charge('lag value scan',N)
                V={w[i-a]if i>=a else 256 for w in docs for i in range(len(w))}
                for v in sorted(V):yield Predicate(0,a,v)
                for b in range(8):yield Predicate(2,a,b)
            for a in range(1,L+2):
                for b in range(a+1,L+2):yield Predicate(1,a,b)
        menu=gen()
    C={};full=(1<<N)-1
    for q in menu:
        B.charge('predicate truth',N+1)
        m=0;j=0
        for w in docs:
            for i in range(len(w)):
                if q.at(w,i):m|=1<<j
                j+=1
        if not m or m==full:continue
        old=C.get(m)
        if old is None or (ul(len(q.wire())),len(q.wire()),q.wire()) <(ul(len(old.wire())),len(old.wire()),old.wire()):C[m]=q
        B.retain(len(C))
    return tuple(sorted(C.values(),key=lambda q:(len(q.wire()),q.wire())))

class Occ:
    def __init__(self):
        self.p=[];self.s=[0]
    def append(self,p):
        assert not self.p or p>self.p[-1]
        self.p.append(p);self.s.append(self.s[-1]+p)
    def count(self,i,K):
        # strictly earlier starts, full donor intervals p+l<=i
        k=bisect_right(self.p,i-1);j=bisect_right(self.p,i-K,0,k)
        return K*j+i*(k-j)-(self.s[k]-self.s[j])
    def count_eligible(self,i):
        return bisect_right(self.p,i-1)

class Document:
    def __init__(self,d,w,weight,old,profiles,B,base,budget,event_base=None):
        self.w=w;self.weight=F(weight);self.pr=profiles;self.n=n=len(w)
        self.old=old
        H=tuple(tuple(key(t,w,i)for u,t in old.heads)for i in range(n))
        C={};self.atoms=tuple(C.setdefault((p,h),len(C))for p,h in zip(profiles,H))
        self.desc=tuple(C);self.occ=[Occ()for _ in C];self.procc=defaultdict(Occ)
        self.hocc=[defaultdict(Occ)for _ in old.heads]
        for i,(a,p,h)in enumerate(zip(self.atoms,self.pr,H)):
            self.occ[a].append(i);self.procc[p].append(i)
            for j,k in enumerate(h):
                if k>=0:self.hocc[j][k].append(i)
        self.H=H
        self.den=[0]+[self.uniform_den(i)+sum(u*self.hocc[j][h].count(i,old.K)for j,((u,t),h)in enumerate(zip(old.heads,H[i]))if h>=0)for i in range(1,n)]
        self.inv=[]
        for i,v in enumerate(w):
            q=F(base(w[:i],v)if event_base is None else event_base(d,i,v))
            if not 0<q<=1:raise ValueError('proper positive base contract')
            self.inv.append(1/q)
        # Sparse groups of actual complete/strict-terminal matching donors.
        # Eligibility is released exactly at p+l, not when matching start seen.
        R=[defaultdict(Counter)for i in range(n)];ret=0
        for l in range(1,min(old.K,n)+1):
            seen=defaultdict(dict)
            for i in range(n-l+1):
                budget.charge('length sweep')
                if i>=l:
                    p=i-l;k=w[p:p+l];a=self.atoms[p]
                    o=seen[k].get(a)
                    if o is None:o=seen[k][a]=Occ()
                    o.append(p)
                Q=seen.get(w[i:i+l],{})
                for a,o in Q.items():
                    budget.charge('matched atom')
                    c=len(o.p)
                    if i+l==n and l<old.K:
                        # Includes completed length l once and every strict
                        # longer donor whose observed length-l prefix matches.
                        c+=o.count(i,old.K)-l*len(o.p)
                    if c:
                        if i+l not in R[i][a]:ret+=1
                        R[i][a][i+l]+=c
                budget.retain(B+ret+4*n)
        # Each sparse group records (atom, actual profile, incumbent weight,
        # endpoint, inv-span times matching interval count).
        self.rows=[];self.oldrows=[]
        for i,D in enumerate(R):
            E=[];O=Counter();J=sorted({j for V in D.values()for j in V});V={};a=F(1);k=i
            for j in J:
                while k<j:a*=self.inv[k];k+=1;budget.charge('inverse span')
                V[j]=a
            for a,Q in D.items():
                p,h=self.desc[a]
                u=1+sum(t for (t,_),x,y in zip(old.heads,H[i],h)if x>=0 and x==y)
                for j,c in Q.items():
                    v=V[j]*c;E.append((a,p,u,j,v));O[j]+=u*v
            self.rows.append(tuple(E));self.oldrows.append(tuple(sorted(O.items())))
        self.matches=ret
    def uniform_den(self,i):
        k=min(i,self.old.K);return k*i-k*(k-1)//2
    def moments(self,i,mask,cache=None):
        """Exact D_i(C) from occurrence-prefix sums (no dense n×context
        denominator). Positive matching masses kept sparse separately."""
        if not mask:return 0
        if cache is not None and mask in cache:return cache[mask].count(i,self.old.K)
        # Count direct or build one occurrence index; caller explicitly can
        # choose/cache only when reused, not an implicit quadratic table.
        return sum(self.procc[p].count(i,self.old.K)for p in bits(mask)if p in self.procc)
    def label_mask(self,labels,c):
        return sum(1<<p for p,x in enumerate(labels)if x==c)
    def suffix(self,labels=None,u=0,budget=None):
        n=self.n;g=self.old.g;V=[F(0)]*(n+1);V[n]=F(1)
        G={}if labels is None else {c:self.label_mask(labels,c)for c in set(labels)if c>=0}
        for i in reversed(range(n)):
            if budget:budget.charge('exact suffix',1+len(self.rows[i]))
            if not i:V[i]=V[i+1];continue
            x=sum(c*V[j]for j,c in self.oldrows[i]);d=self.den[i];c=-1 if labels is None else labels[self.pr[i]]
            if c>=0 and u:
                m=G[c];d+=u*self.moments(i,m)
                x+=u*sum(v*V[j]for a,p,w,j,v in self.rows[i]if m>>p&1)
            V[i]=(1-g)*V[i+1]+g*x/d
        return V
    def posterior(self,budget):
        """Exact old joint donor-copy posterior, grouped by query position,
        donor profile and old feature weight. Not a per-onset normalization."""
        V=self.suffix(budget=budget);n=self.n;g=self.old.g
        A=[F(0)]*(n+1);A[0]=F(1);R=[]
        for i in range(n):
            budget.charge('posterior',1+len(self.rows[i]))
            if not i:A[i+1]+=A[i];R.append((F(0),()));continue
            A[i+1]+=A[i]*(1-g);C=Counter();z=A[i]*g/self.den[i]
            for a,p,w,j,v in self.rows[i]:
                x=z*w*v;A[j]+=x;C[(p,w)]+=x*V[j]/V[0]*self.weight
            R.append((sum(C.values()),tuple(C.items())))
        assert A[n]==V[0]
        return tuple(R)

class Ledger:
    def __init__(self,docs,old,base,menu=None,weights=None,budget=None,event_base=None):
        budget=budget or Budget();self.B=budget;self.docs=tuple(bytes(w)for w in docs);self.old=old;self.base=base
        if not self.docs or any(not w for w in self.docs):raise ValueError('nonempty external documents')
        self.weights=tuple(map(F,weights))if weights is not None else(F(1),)*len(self.docs)
        if len(self.weights)!=len(self.docs)or min(self.weights)<=0:raise ValueError('weights')
        self.menu=actual_offers(self.docs,menu,budget);C={};P=[]
        for w in self.docs:
            R=[]
            for i in range(len(w)):
                budget.charge('atom truth',len(self.menu)+1)
                z=sum(1<<j for j,q in enumerate(self.menu)if q.at(w,i));R.append(C.setdefault(z,len(C)))
            P.append(tuple(R))
        self.profiles=tuple(C);self.full=(1<<len(C))-1
        self.masks=tuple(sum(1<<p for p,z in enumerate(self.profiles)if z>>j&1)for j in range(len(self.menu)))
        self.D=[]
        ret=len(C)+len(self.menu)+sum(map(len,self.docs))*2
        for d,(w,m,pr)in enumerate(zip(self.docs,self.weights,P)):
            D=Document(d,w,m,old,pr,ret,base,budget,event_base);self.D.append(D);ret+=D.matches;budget.retain(ret)
        self.oldraw=self.raw();self.oldpaid=fee(self.oldraw,len(old.wire()))
        self._oracle=None;self._posterior=None
    def labels(self,t):
        C={}
        for D in self.D:
            for i,p in enumerate(D.pr):
                c=key(t,D.w,i)
                if p in C and C[p]!=c:raise ValueError('outside offered feature quotient')
                C[p]=c
        return tuple(C[i]for i in range(len(self.profiles)))
    def raw(self,labels=None,u=0):
        B=Counter()
        for D in self.D:atom(B,D.suffix(labels,u,self.B)[0],D.weight)
        return B
    def oracle(self):
        if self._oracle is None:
            # Saturated empirical proper causal predictor. External horizon not
            # an input to predictor; reset history alone is sufficient.
            H=defaultdict(Counter);T={};B=Counter()
            for D in self.D:
                k=0
                for i,y in enumerate(D.w):
                    self.B.charge('empirical causal oracle')
                    H[k][y]+=D.weight;atom(B,D.inv[i],D.weight)
                    k=T.setdefault((k,y),len(T)+1)
                    self.B.retain(len(T)+len(H))
            for k,C in H.items():
                d=sum(C.values())
                for y,m in C.items():atom(B,m/d,m)
            self._oracle=B
        return self._oracle
    def cap(self,byte_cap=None):
        U=enclosure(bag_add(self.oracle(),minus(self.oldraw)),16)[1]
        # Strict gain: extra physical cost < possible raw gain; outward ceil.
        c=len(self.old.wire())+(max(0,-(-U.numerator//U.denominator))-1)//8
        c=max(len(self.old.wire()),c)
        return c if byte_cap is None else min(c,byte_cap)
    def posterior(self):
        if self._posterior is None:self._posterior=tuple(D.posterior(self.B)for D in self.D)
        return self._posterior
    def class_aux(self,mask,u):
        R=Counter()
        for D,P in zip(self.D,self.posterior()):
            for i,p in enumerate(D.pr):
                if not(mask>>p&1)or not i:continue
                m,C=P[i];self.B.charge('class auxiliary',1+len(C))
                if not m:continue
                for (q,w),x in C:
                    if mask>>q&1:atom(R,F(w+u,w),x)
                d=D.den[i];atom(R,F(d,d+u*D.moments(i,mask)),m)
        return R
    def splits(self,region):
        # Local truth quotient, same orientation and exact minimum record fee.
        C={}
        for j,m in enumerate(self.masks):
            r=m&region
            if not r or r==region:continue
            p=self.menu[j];v=C.get(r)
            if v is None or (len(p.wire()),p.wire())<(len(v.wire()),v.wire()):C[r]=p
        return tuple((region^r,r,p)for r,p in sorted(C.items()))

def observer_prefix(M,w,base,alphabet):
    """Independent literal donor-index pending-word evaluator; no offline
    matches, no future length in launch law, strict terminal pending summed."""
    V={b'':F(1)};h=b''
    for y in w:
        R=Counter()
        for pending,m in V.items():
            if pending:
                if pending[0]==y:R[pending[1:]]+=m
                continue
            b=F(base(h,y));g=M.g if h else F(0)
            R[b'']+=m*(1-g)*b
            if not g:continue
            J=[(h[p:p+l],M.weight(h,len(h),p))for p in range(len(h))for l in range(1,min(M.K,len(h)-p)+1)]
            d=sum(x for a,x in J)
            for a,x in J:
                if a[0]==y:R[a[1:]]+=m*g*x/d
        V=R;h+=bytes((y,))
    return sum(V.values())
