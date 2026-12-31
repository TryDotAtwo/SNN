"""Exact stochastic abstraction certificate and low-bit factor model compiler.

All model fitting below is reference-law distillation (no observations): greedy
partition/row proposals floating, every emitted candidate's guarantee exact
rational interval. No claim of global partition/codec optimum.
"""
from fractions import Fraction as F
from decimal import Decimal, Context, ROUND_HALF_EVEN
from functools import lru_cache
from collections import defaultdict
import math,struct
import numpy as np

def grouped(a,g,m):
    r=[F(0)]*m
    for x,j in zip(a,g):r[j]+=x
    return r

def lift_row(A,B,s,g):
    """A[y][s][t] and B[y][i][j], return fine row C for every y.
    STOP separately: Cstop[s]=Bstop[g[s]]. Typed g must preserve public labels.
    """
    n=len(g);m=max(g)+1;allrows=[]
    groups=[[t for t in range(n) if g[t]==j] for j in range(m)]
    assert all(groups)
    for a,b in zip(A,B):
        a=list(map(F,a[s]));b=list(map(F,b[g[s]]));z=grouped(a,g,m)
        row=[F(0)]*n
        for t in range(n):
            j=g[t];row[t]=b[j]*a[t]/z[j] if z[j] else b[j]/len(groups[j])
        assert grouped(row,g,m)==b
        allrows.append(row)
    return allrows

def initial_lift(alpha,beta,g):
    m=len(beta);z=grouped(alpha,g,m);counts=[g.count(j) for j in range(m)]
    assert min(counts)>0
    return [beta[j]*alpha[s]/z[j] if z[j] else beta[j]/counts[j]
            for s,j in enumerate(g)]

def check_sim(alpha,A,f,beta,B,h,H,c,d,d_stop=F(1),labels_A=None,labels_B=None):
    """Exact sufficient *static* lifting simulation, arbitrary nonnegative H,
    subprob rows for prefix and separately typed STOP. No completeness claim."""
    n=len(alpha);m=len(beta)
    if not (0<=c<=1 and 0<=d<=1 and 0<=d_stop<=1 and len(H)==m and all(len(hh)==n and all(v>=0 for v in hh) and sum(hh)<=1 for hh in H)):return False
    if labels_A is not None and any(H[i][j] and labels_B[i]!=labels_A[j] for i in range(m) for j in range(n)):return False
    if any(sum(beta[i]*H[i][j] for i in range(m))<c*alpha[j] for j in range(n)):return False
    if any(h[i]<d_stop*sum(H[i][j]*f[j] for j in range(n)) for i in range(m)):return False
    if set(A)!=set(B):return False
    return all(sum(B[x][i][k]*H[k][j] for k in range(m))>=d*sum(H[i][k]*A[x][k][j] for k in range(n)) for x in A for i in range(m) for j in range(n))

def disjoint_envelope(A,H,g):
    """Unnormalized minimum per compressed event+target row for B H >= H A.
    H rows are distributions with strictly positive entries in their fiber and
    zero elsewhere. The row sum gives exact continuous minmax normalization.
    """
    m=len(H);n=len(g);assert all(sum(row)==1 for row in H)
    assert all((H[i][s]>0)==(g[s]==i) for i in range(m) for s in range(n))
    ans={}
    for y,a in A.items():
        ans[y]=[[max(sum(H[i][s]*a[s][t] for s in range(n))/H[j][t]
                      for t in range(n) if g[t]==j) for j in range(m)] for i in range(m)]
    return ans

def dyadic_envelope(a,L):
    """Exact max-min positive log-integer row, exponents 0..L, zero targets optional."""
    a=list(map(F,a));assert L>=0 and all(v>=0 for v in a) and any(a)
    best=(-1,None)
    for r in sorted({F(1<<k)/v for v in a if v for k in range(L+1)}):
        q=[]
        for v in a:
            w=r*v;k=0
            while k<L and (1<<k)<w:k+=1
            if (1<<k)<w:break
            q.append(k)
        if len(q)==len(a):
            d=r/sum(1<<k for k in q)
            if d>best[0]:best=d,q
    d,q=best;z=min(q);return d,tuple(v-z for v in q)

def model_shapes(K,n,C):
    return [(n,K),(K,C),(C,n,n),(n,)]

def read_model(cp):
    magic=cp[:4];assert magic in (b'SLM1',b'SLG1')
    L,=struct.unpack_from('<H',cp,4);a=list(cp[6:6+L]);n,C=struct.unpack_from('<HH',cp,6+L)
    assert len(set(a))==L and L<=256 and n>0 and C>0
    K=L+int(L<256);p=10+L
    if magic==b'SLM1':widths=(4,4,4,4)
    else:widths=tuple(cp[p:p+4]);p+=4
    assert len(widths)==4 and all(1<=w<=4 for w in widths)
    Q=[]
    for shape,w in zip(model_shapes(K,n,C),widths):
        N=math.prod(shape);l=(N*w+7)//8;z=int.from_bytes(cp[p:p+l],'little');p+=l
        assert z>>(N*w)==0
        Q.append(np.array([(z>>(i*w))&((1<<w)-1) for i in range(N)],np.uint8).reshape(shape))
    assert p==len(cp);return a,n,C,tuple(Q),widths

def wire_size(L,n,C,widths):
    return 10+L+4*(tuple(widths)!=(4,4,4,4))+sum((math.prod(sh)*b+7)//8 for sh,b in zip(model_shapes(L+int(L<256),n,C),widths))

def pack_model(a,n,C,Q,widths):
    assert all(1<=b<=4 for b in widths) and len(set(a))==len(a)
    out=bytearray(b'SLM1' if tuple(widths)==(4,4,4,4) else b'SLG1')
    out+=struct.pack('<H',len(a))+bytes(a)+struct.pack('<HH',n,C)
    if tuple(widths)!=(4,4,4,4):out+=bytes(widths)
    for sh,q,b in zip(model_shapes(len(a)+int(len(a)<256),n,C),Q,widths):
        assert q.shape==sh and np.max(q)<(1<<b)
        x=0
        for i,v in enumerate(q.ravel()):x|=int(v)<<(i*b)
        out+=x.to_bytes((q.size*b+7)//8,'little')
    assert len(out)==wire_size(len(a),n,C,widths);return bytes(out)

def exact_rows(q):
    k=q.shape[-1];rows=[]
    for row in q.reshape(-1,k):
        v=[1<<int(x) for x in row];z=sum(v);rows.append([F(x,z) for x in v])
    return rows

class Factor:
    """Portable source. Caller supplies identical external reset schedule.
    E emits input category x; G_x chooses hidden operation; T_o updates state.
    """
    def __init__(self,cp):
        self.a,self.n,self.C,self.Q,self.widths=read_model(cp)
        self.E,self.G,self.T,self.pi=map(exact_rows,self.Q)
        self.pi=self.pi[0];self.K=len(self.G)
        self.T=[self.T[o*self.n:(o+1)*self.n] for o in range(self.C)]
        self.map={x:i for i,x in enumerate(self.a)};self.reset()
    def reset(self):self.p=list(self.pi)
    def law(self):
        cat=[sum(self.p[s]*self.E[s][x] for s in range(self.n)) for x in range(self.K)]
        if len(self.a)<256:out=[cat[-1]/(256-len(self.a))]*256
        else:out=[F(0)]*256
        for x,i in self.map.items():out[x]=cat[i]
        return out
    def observe(self,b):
        x=self.map.get(b,len(self.a));z=[self.p[s]*self.E[s][x] for s in range(self.n)]
        p=sum(z);assert p>0
        self.p=[sum(z[s]*self.G[x][o]*self.T[o][s][t] for s in range(self.n) for o in range(self.C))/p for t in range(self.n)]
        return p/(256-len(self.a)) if x==len(self.a) else p

def float_law(q):
    q=np.exp2(q.astype(np.float64));return q/q.sum(axis=-1,keepdims=True)

def occupancy_float(E,G,T,pi,D):
    O=E@G;P=np.einsum('so,ost->st',O,T,optimize=True)
    w=np.zeros_like(pi);p=pi.copy()
    for _ in range(D):w+=p;p=p@P
    return w,O

def partition_stats(E,T,pi,w,O,groups):
    """Model-law expected count tables and entropy constants, float proposals."""
    n=len(pi);m=len(groups)
    Z=np.zeros((n,m))
    for j,G in enumerate(groups):Z[G,j]=1
    FE=Z.T@(w[:,None]*E)
    Tg=T@Z;W=O.T*w
    FT=np.einsum('si,osj,os->oij',Z,Tg,W,optimize=True)
    fpi=pi@Z
    EC=float(np.einsum('s,sx,sx->',w,E,np.log2(E)))
    TC=float(np.sum(W[:,:,None]*Tg*np.log2(Tg)))
    PC=float(np.sum(fpi*np.log2(fpi)))
    return (FE,FT,fpi),(EC,TC,PC)

def continuous_loss(stats):
    fs,cs=stats
    return math.fsum(c-float(np.sum(a*np.log2(a/a.sum(axis=-1,keepdims=True)))) for a,c in zip(fs,cs))

def dendrogram(E,G,T,pi,D):
    w,O=occupancy_float(E,G,T,pi,D);groups=[[s] for s in range(len(pi))]
    seq=[];trials=0
    while True:
        st=partition_stats(E,T,pi,w,O,groups)
        seq.append((tuple(tuple(g) for g in groups),st))
        if len(groups)==1:break
        best=None
        for i in range(len(groups)):
            for j in range(i):
                trial=[r[:] for r in groups]
                trial[j]=sorted(trial[j]+trial[i]);trial.pop(i)
                z=partition_stats(E,T,pi,w,O,trial);val=continuous_loss(z);trials+=1
                key=(val,j,i)
                if best is None or key<best[0]:best=key,trial
        groups=best[1]
    return seq,trials

def row_propose(a,maxexp):
    """Complete one-row breakpoint menu, float ranking only.
    Any winner is a valid row. Exact final interval does not rely on ranking.
    """
    a=np.asarray(a,np.float64);a=a/a.sum();n=len(a)
    k=np.arange(maxexp);j,i=np.meshgrid(k,np.arange(n),indexing='xy')
    gains=(a[:,None]/np.exp2(j)).ravel()
    order=np.argsort(gains,kind='stable');ii=i.ravel()[order];jj=j.ravel()[order]
    A=maxexp-np.r_[0.,np.cumsum(a[ii])]
    S=(1<<maxexp)*n-np.r_[0,np.cumsum(1<<jj)]
    h=int(np.argmax(A-np.log2(S)));q=np.full(n,maxexp)-np.bincount(ii[:h],minlength=n)
    q-=q.min();assert q.max()<=maxexp and q.min()==0;return q.astype(np.uint8)

def array_propose(counts,bits):
    q=np.array([row_propose(a,(1<<bits)-1) for a in counts.reshape(-1,counts.shape[-1])],np.uint8).reshape(counts.shape)
    return q

def menu(cp,D):
    a,n,C,Q,ws=read_model(cp);E,G,T,pi=map(float_law,Q)
    seq,trials=dendrogram(E,G,T,pi,D);rows=[];stores={}
    for groups,(tables,cs) in seq:
        m=len(groups);choices=[]
        for i,(cnt,c) in enumerate(zip(tables,cs)):
            opts={}
            for b in range(1,5):
                q=array_propose(cnt,b);P=float_law(q);loss=c-float(np.sum(cnt*np.log2(P)))
                opts[b]=(q,max(0.,loss))
            choices.append(opts)
        stores[m]=groups,choices
        for be in range(1,5):
            for bt in range(1,5):
                for bp in range(1,5):
                    widths=(be,4,bt,bp);loss=choices[0][be][1]+choices[1][bt][1]+choices[2][bp][1]
                    rows.append((wire_size(len(a),m,C,widths),loss,m,widths))
    return rows,stores,trials

def materialize(cp,stores,row):
    a,n,C,Q,ws=read_model(cp);wire,loss,m,(be,bg,bt,bp)=row
    groups,choices=stores[m];q=(choices[0][be][0],Q[1],choices[1][bt][0],choices[2][bp][0])
    model=pack_model(a,m,C,q,(be,bg,bt,bp));assert len(model)==wire
    g=[None]*n
    for i,G in enumerate(groups):
        for s in G:g[s]=i
    return model,g

def floor(x):return x.numerator//x.denominator
def ceil(x):return -floor(-x)
@lru_cache(None)
def ln_i(z,prec):
    assert z>0
    if z==1:return F(0),F(0)
    m=Decimal(z).ln(context=Context(prec=prec,rounding=ROUND_HALF_EVEN));a=m.as_tuple()
    u=int(''.join(map(str,a.digits)) or '0')*(-1 if a.sign else 1)
    s=F(10)**a.exponent
    return s*(u-1),s*(u+1)
@lru_cache(None)
def log2_i(r,prec):
    l,u=ln_i(r.numerator,prec);a,b=ln_i(r.denominator,prec);c,d=ln_i(2,prec)
    x=l-b;y=u-a
    return min(x/c,x/d),max(y/c,y/d)

def kl_int(A,B,K,prec):
    """Nonnegative KL interval in integer units of 1/K."""
    l=u=0
    for p,q in zip(A,B):
        if not p:continue
        if not q:raise ValueError('infinite KL')
        a,b=log2_i(p/q,prec);l+=floor(K*p*a);u+=ceil(K*p*b)
    return max(0,l),max(0,u)

class ExactReference:
    def __init__(self,source,D):
        self.src=Factor(source);self.D=D;s=self.src;n=s.n;C=s.C
        self.O=[[sum(s.E[i][x]*s.G[x][o] for x in range(s.K)) for o in range(C)] for i in range(n)]
        self.P=[[sum(self.O[i][o]*s.T[o][i][j] for o in range(C)) for j in range(n)] for i in range(n)]
        assert all(sum(row)==1 for row in self.O+self.P)
        self.oc_cache={}
    def occupancy(self,K):
        if K in self.oc_cache:return self.oc_cache[K]
        s=self.src;n=s.n
        pl=[[floor(K*v) for v in row] for row in self.P];pu=[[ceil(K*v) for v in row] for row in self.P]
        a=[floor(K*v) for v in s.pi];b=[ceil(K*v) for v in s.pi]
        l=[0]*n;u=[0]*n
        for _ in range(self.D):
            l=[x+y for x,y in zip(l,a)];u=[x+y for x,y in zip(u,b)]
            a=[sum(a[i]*pl[i][j] for i in range(n))//K for j in range(n)]
            b=[min(K,(sum(b[i]*pu[i][j] for i in range(n))+K-1)//K) for j in range(n)]
        assert sum(l)<=self.D*K<=sum(u)
        self.oc_cache[K]=l,u;return l,u
    def certificate(self,target,g,tol=F(1,10**6)):
        """Guaranteed expected raw KL upper over exactly D bytes/categories.
        We enclose the *path KL bound*, not estimate actual KL. If o hidden,
        joint operation path is a legitimate data-processing upper.
        """
        a=self.src;b=Factor(target);n=a.n;m=b.n;C=a.C
        assert a.a==b.a and a.C==b.C and len(g)==n and sorted(set(g))==list(range(m))
        # Precision bound from finite-horizon rounding and requested report accuracy.
        # Adaptive doubling below verifies actual interval width, no silent tolerance.
        num=(self.D+1)**2*(n+1)**2*(a.K+C*n+1)*100*tol.denominator
        K=1<<max(8,int(num//tol.numerator).bit_length())
        # per-phase ratios, exact; clipping d=min(1,...) safe if no losses.
        r0=[q/p for p,q in zip(grouped(a.pi,g,m),b.pi) if p];ci=min(F(1),*r0)
        de=min(F(1),*(b.E[g[s]][x]/a.E[s][x] for s in range(n) for x in range(a.K) if a.E[s][x]))
        dg=min(F(1),*(b.G[x][o]/a.G[x][o] for x in range(a.K) for o in range(C) if a.G[x][o]))
        Tg=[[grouped(a.T[o][s],g,m) for s in range(n)] for o in range(C)]
        dt=min(F(1),*(b.T[o][g[s]][j]/Tg[o][s][j] for o in range(C) for s in range(n) for j in range(m) if Tg[o][s][j]))
        while True:
            prec=K.bit_length()+3
            l,u=kl_int(grouped(a.pi,g,m),b.pi,K,prec)
            go=[kl_int(a.G[x],b.G[x],K,prec) for x in range(a.K)]
            sl=[];su=[]
            for s in range(n):
                x,y=kl_int(a.E[s],b.E[g[s]],K,prec)
                for v,(i,j) in zip(a.E[s],go):x+=floor(v*i);y+=ceil(v*j)
                for o,v in enumerate(self.O[s]):
                    i,j=kl_int(Tg[o][s],b.T[o][g[s]],K,prec)
                    x+=floor(v*i);y+=ceil(v*j)
                sl.append(x);su.append(y)
            wl,wu=self.occupancy(K)
            lo=F(l*K+sum(x*y for x,y in zip(wl,sl)),K*K)
            hi=F(u*K+sum(x*y for x,y in zip(wu,su)),K*K)
            if hi-lo<=tol:
                return {'path_kl_interval':(lo,hi),'c_initial':ci,'d_emit':de,'d_operator':dg,'d_transition':dt,'d_per_byte':de*dg*dt,'scale_bits':K.bit_length()-1,'occupancy_interval_total':(F(sum(wl),K),F(sum(wu),K))}
            K=K*K

def modular_rows(q,p):
    k=q.shape[-1];out=[]
    for row in q.reshape(-1,k):
        a=[1<<int(x) for x in row];z=sum(a)%p
        if not z:raise ZeroDivisionError
        out.append([v*pow(z,-1,p)%p for v in a])
    return np.array(out,np.int64).reshape(q.shape)

def independent_rows(X,p):
    basis={};idx=[]
    for i,row in enumerate(X):
        a=[int(x)%p for x in row]
        for j,b in sorted(basis.items()):
            v=a[j]
            if v:a=[(x-v*y)%p for x,y in zip(a,b)]
        j=next((j for j,v in enumerate(a) if v),None)
        if j is not None:
            inv=pow(a[j],-1,p);basis[j]=[x*inv%p for x in a];idx.append(i)
    return idx

def detmod(X,p):
    a=[[int(x)%p for x in row] for row in X];d=1
    for j in range(len(a)):
        i=next((i for i in range(j,len(a)) if a[i][j]),None)
        if i is None:return 0
        if i!=j:a[j],a[i]=a[i],a[j];d=-d
        v=a[j][j];d=d*v%p;inv=pow(v,-1,p)
        for i in range(j+1,len(a)):
            r=a[i][j]*inv%p
            a[i]=[(x-r*y)%p for x,y in zip(a[i],a[j])]
    return d%p

def rank_witness(cp,p=65521):
    """Nonzero modular minor of two-category joint probability proves exact
    rational Hankel rank n. Prime below 2^16 allows int64 dense sums if checked."""
    a,n,C,Q,ws=read_model(cp);assert all(p%d for d in range(2,math.isqrt(p)+1))
    assert max(n,C)*(p-1)**2<(1<<63)
    E,G,T,pi=[modular_rows(q,p) for q in Q];R=[]
    for x in range(len(G)):
        A=(G[x]@T.reshape(C,n*n)%p).reshape(n,n)
        R.append(((pi*E[:,x]%p)@A)%p)
    R=np.array(R);I=independent_rows(R,p);J=independent_rows(E.T,p)
    if len(I)<n or len(J)<n:return {'proved_rank':0,'modular_ranks':(len(I),len(J)),'prime':p}
    h=R[I]@E[:,J]%p;d=detmod(h,p);assert d
    return {'proved_rank':n,'prime':p,'row_categories':I,'col_categories':J,'det_mod_prime':d}

def max_coarse(p,q):
    """Maximal coupling of two categorical marginals (diagonal + residual)."""
    a=[min(x,y) for x,y in zip(p,q)];u=[x-v for x,v in zip(p,a)];w=[x-v for x,v in zip(q,a)];r=sum(u)
    assert sum(w)==r
    return a,u,[v/r for v in w] if r else [F(0)]*len(w)

def max_joint(p,q,g):
    """Fine p and coarse q, preserving both marginals, max group agreement."""
    z=grouped(p,g,len(q));a,u,v=max_coarse(z,q)
    return [[(p[t]/z[g[t]])*(a[g[t]]*int(g[t]==j)+u[g[t]]*v[j]) if z[g[t]] else F(0) for j in range(len(q))] for t in range(len(p))]

def safe_add_nonnegative(a,b):
    if np.any(a<0) or np.any(b<0) or int(np.max(a))+int(np.max(b))>(1<<63)-1:
        raise OverflowError('int64 nonnegative addition')
    return a+b

def paired_certificate(ref,target,g):
    """Finite-horizon Bellman upper, adaptive between two *causal extension*
    couplings; both fine original and coarse comparison projections exact.
    All arithmetic interval directed on capped int64 accumulators; a too-large
    case raises OverflowError, caller may keep deterministic certificate.
    Certificate only; no extra pair state deployed.
    """
    a=ref.src;b=Factor(target);n=a.n;m=b.n;C=a.C;D=ref.D
    assert a.a==b.a and a.C==b.C and sorted(set(g))==list(range(m)) and len(g)==n
    # Each original full phase has KL bound max(-log2 Q). This bounds each
    # deterministic candidate and hence optimal value; reserve for interval rounding.
    maxL=max(q.denominator.bit_length() for row in b.E for q in row)+max(q.denominator.bit_length() for row in b.G for q in row)+max(q.denominator.bit_length() for oq in b.T for row in oq for q in row)
    axis=max(n,m,C,a.K)
    # Balance directed coefficient and value rounding under signed-64 headroom.
    total_bits=60-(D*(maxL+8)+8).bit_length()
    bp=(total_bits+(axis*D*(maxL+8)+1).bit_length())//2;bv=total_bits-bp
    if bv<2 or bp<axis.bit_length()+1:raise OverflowError('precision/physical cap')
    P=1<<bp;V=1<<bv;prec=bp+bv+5
    groups=[np.flatnonzero(np.asarray(g)==j) for j in range(m)]
    max64=(1<<63)-1
    def bound(z,upper):
        if isinstance(z,(F,int)):return (ceil if upper else floor)(P*z)
        return np.array([bound(x,upper) for x in z],np.int64)
    def safe(coef,vv,axis=-1):
        # Nonnegative dot products, max coefficient sum known exactly.
        if np.any(coef<0) or np.any(vv<0):raise OverflowError('negative interval operand')
        if int(np.max(coef))*coef.shape[axis]>max64:raise OverflowError('int64 coefficient sum')
        mx=int(np.max(coef.sum(axis=axis)));mv=int(np.max(vv))
        if mx*mv+P>max64:raise OverflowError('int64 product/sum')
    def div(z,upper):return (z+(P-1 if upper else 0))//P
    Tg=[[grouped(a.T[o][s],g,m) for s in range(n)] for o in range(C)]
    go=[kl_int(a.G[x],b.G[x],V,prec) for x in range(a.K)]
    local=np.empty((2,n,m),np.int64);tc=np.empty((2,C,n,m),np.int64)
    for s in range(n):
        gl=sum(floor(v*j[0]) for v,j in zip(a.E[s],go));gu=sum(ceil(v*j[1]) for v,j in zip(a.E[s],go))
        for i in range(m):
            l,u=kl_int(a.E[s],b.E[i],V,prec);local[:,s,i]=l+gl,u+gu
            for o in range(C):tc[:,o,s,i]=kl_int(Tg[o][s],b.T[o][i],V,prec)
    # Full interval coefficient preparation, exact rational at every cell.
    TP=[];OP=[];Cond=[];Diag=[];ResP=[];ResQ=[]
    for upper in (False,True):
        TP.append(bound(a.T,upper));OP.append(bound(ref.O,upper))
        cond=np.empty((C,n,n),np.int64)
        da=np.empty((C,n,m,m),np.int64);rp=np.empty_like(da);rq=np.empty_like(da)
        for o in range(C):
            for s in range(n):
                for t in range(n):
                    z=Tg[o][s][g[t]];cond[o,s,t]=bound(a.T[o][s][t]/z,upper) if z else 0
                for i in range(m):
                    d,u,v=max_coarse(Tg[o][s],b.T[o][i])
                    da[o,s,i]=bound(d,upper);rp[o,s,i]=bound(u,upper);rq[o,s,i]=bound(v,upper)
        Cond.append(cond);Diag.append(da);ResP.append(rp);ResQ.append(rq)
    vv=[np.zeros((n,m),np.int64),np.zeros((n,m),np.int64)]
    g=np.asarray(g);states=np.arange(n);action_counts=[0,0]
    for _ in range(D):
        ans=[]
        for k,upper in enumerate((False,True)):
            z=vv[k];zg=z[states,g]
            safe(TP[k],zg);det=safe_add_nonnegative(tc[k],div(TP[k]@zg,upper)[:,:,None])
            # X[o,s,e,j]=conditional fine-target expected V(t,j) in group e.
            X=np.empty((C,n,m,m),np.int64)
            for e,ix in enumerate(groups):
                cc=Cond[k][:,:,ix];v=z[ix,:];safe(cc,v)
                X[:,:,e,:]=div(cc@v,upper)
            diag=X[:,:,np.arange(m),np.arange(m)]
            safe(Diag[k],diag)
            z0=div(np.einsum('osie,ose->osi',Diag[k],diag,optimize=False),upper)
            safe(ResQ[k],X)
            R=div(np.einsum('osij,osej->osie',ResQ[k],X,optimize=False),upper)
            safe(ResP[k],R)
            z1=div(np.sum(ResP[k]*R,axis=-1),upper)
            cou=safe_add_nonnegative(z0,z1)
            if upper:
                action_counts[0]+=int(np.sum(det<=cou));action_counts[1]+=int(np.sum(cou<det))
            v=np.minimum(det,cou)
            safe(OP[k],v)
            ans.append(safe_add_nonnegative(local[k],div(np.einsum('so,osi->si',OP[k],v,optimize=False),upper)))
        vv=ans;assert np.all(vv[0]<=vv[1])
    # Two initial coupling options, exact final average with interval values.
    ig=grouped(a.pi,list(g),m);l,u=kl_int(ig,b.pi,V,prec)
    det0=[F(j,V)+sum(a.pi[s]*F(int(z[s,g[s]]),V) for s in range(n)) for j,z in zip((l,u),vv)]
    J=max_joint(a.pi,b.pi,list(g))
    cou0=[sum(J[s][i]*F(int(z[s,i]),V) for s in range(n) for i in range(m)) for z in vv]
    lo=min(det0[0],cou0[0]);hi=min(det0[1],cou0[1])
    assert lo<=hi
    return {'path_kl_interval':(lo,hi),'det_initial_interval':det0,'max_initial_interval':cou0,'coefficient_bits':bp,'value_bits':bv,'upper_action_counts':action_counts,'paired_states':n*m,'coefficient_array_bytes':sum(x.nbytes for L in (TP,OP,Cond,Diag,ResP,ResQ) for x in L)+tc.nbytes+local.nbytes}

def verify_cover(H,r,b,dual=None):
    """Exact minimum-sum cover primal/dual certificate. H rows nonnegative."""
    m=len(H);n=len(r)
    if len(b)!=m or any(x<0 for x in b) or any(sum(b[i]*H[i][j] for i in range(m))<r[j] for j in range(n)):return False
    if dual is None:return True
    return len(dual)==n and all(x>=0 for x in dual) and all(sum(H[i][j]*dual[j] for j in range(n))<=1 for i in range(m)) and sum(b)==sum(r[j]*dual[j] for j in range(n))

def solve_linear(A,b):
    n=len(b);a=[list(map(F,row))+[F(y)] for row,y in zip(A,b)]
    for j in range(n):
        k=next((k for k in range(j,n) if a[k][j]),None)
        if k is None:return None
        a[k],a[j]=a[j],a[k];z=a[j][j];a[j]=[x/z for x in a[j]]
        for k in range(n):
            if k!=j:
                z=a[k][j]
                a[k]=[x-z*y for x,y in zip(a[k],a[j])]
    return [a[j][-1] for j in range(n)]

def exact_cover_small(H,r,max_bases):
    """Complete exact finite vertex oracle if declared basis work fits;
    otherwise unresolved; do not mistake no certificate for impossible.
    """
    from itertools import combinations
    m=len(H);n=len(r);assert m and all(len(h)==n and all(x>=0 for x in h) for h in H) and all(x>=0 for x in r)
    if any(r[j]>0 and all(H[i][j]==0 for i in range(m)) for j in range(n)):return {'status':'infeasible'}
    k=math.comb(m+n,m)
    if k>max_bases:return {'status':'unresolved','required_bases':k}
    A=[[F(i==j) for i in range(m)] for j in range(m)]+[[H[i][j] for i in range(m)] for j in range(n)]
    R=[F(0)]*m+list(r);best=None
    for J in combinations(range(m+n),m):
        x=solve_linear([A[j] for j in J],[R[j] for j in J])
        if x is not None and verify_cover(H,r,x) and (best is None or sum(x)<sum(best)):best=x
    assert best is not None
    return {'status':'exact','value':sum(best),'row':best,'bases':k}
