"""Finite-base exchangeable parent sharing: exact projected atom
Dirichlet, adaptive atom/type/rank moment convolution, physical row
likelihood quotient. No natural corpus."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import comb,factorial,prod
from pretrain_architecture_hierarchical_count_20261231 import Row,rising,uvar,readvar
from pretrain_architecture_partition_share_20261231 import rat,readrat

def hk(H):return tuple(sorted((v,n)for v,n in H.items()if n))
class Impossible(ValueError):pass

def row_vector(row,n,atoms):
    n=tuple(n);assert len(n)==len(row.beta)and all(isinstance(x,int)and x>=0 for x in n)
    den=rising(row.kappa,sum(n));v=tuple(prod(rising(a+row.share*g,k)for a,g,k in zip(row.beta,z,n))/den for z in atoms)
    if all(x==v[0]for x in v):
        if not v[0]:raise Impossible('impossible row evidence')
        return None,v[0]
    s=sum(v,F(0))
    if not s:raise Impossible('impossible row evidence')
    return tuple(x/s for x in v),s

def rank_basis(K,r):
    """Independent ACTUAL nonnegative likelihood rows; elimination also
    tracks expressions of echelon rows in original basis."""
    B=[];R={};ops=0
    for v,n in K:
        a=list(v);c=[F(0)]*len(B)
        for p,(row,coef)in sorted(R.items()):
            z=a[p]
            if z:
                a=[x-z*y for x,y in zip(a,row)];c=[x+z*y for x,y in zip(c,coef)];ops+=r+len(B)
        p=next((j for j,x in enumerate(a)if x),None)
        if p is None:continue
        z=a[p];a=[x/z for x in a];k=len(B);B.append(v);c=[-x/z for x in c]+[1/z]
        for j,(row,coef)in list(R.items()):
            q=row[p];D=coef+[F(0)]
            if q:row=[x-q*y for x,y in zip(row,a)];D=[x-q*y for x,y in zip(D,c)];ops+=r+k+1
            R[j]=(row,D)
        R[p]=(a,c)
    out=[]
    for v,n in K:
        a=list(v);c=[F(0)]*len(B)
        for p,(row,coef)in sorted(R.items()):
            z=a[p]
            if z:a=[x-z*y for x,y in zip(a,row)];c=[x+z*y for x,y in zip(c,coef)];ops+=r+len(B)
        assert not any(a) and tuple(sum(x*b[j]for x,b in zip(c,B))for j in range(r))==v
        out.append((tuple(c),n))
    return tuple(B),tuple(out),ops

def linear_product(K,k,stats):
    P={(0,)*k:F(1)}
    for v,n in K:
        for _ in range(n):
            Q=defaultdict(F);L=[(j,x)for j,x in enumerate(v)if x]
            for m,p in P.items():
                for j,x in L:
                    a=list(m);a[j]+=1;Q[tuple(a)]+=p*x;stats['outer_terms']+=1
            P={m:x for m,x in Q.items()if x};stats['peak_outer_coefficients']=max(stats['peak_outer_coefficients'],len(P))
    return P

def exact_direct(K,alpha,stats):
    r=len(alpha);n=sum(m for _,m in K);P=linear_product(K,r,stats)
    A=[]
    for a in alpha:
        t=[F(1)]
        for i in range(n):t.append(t[-1]*(a+i))
        A.append(t)
    z=sum((x*prod(a[i]for a,i in zip(A,m))for m,x in P.items()),F(0))/rising(sum(alpha),n)
    stats['moment_terms']=len(P);return z

def compositions(n,k):
    if k==0:
        if n==0:yield ()
    elif k==1:yield (n,)
    else:
        for j in range(n+1):
            for z in compositions(n-j,k-1):yield (j,)+z
def multi_coeff(m):
    a=0;v=1
    for j in m:v*=comb(a+j,j);a+=j
    return v

def series(B,alpha,D,rect,stats):
    """Euler derivative recurrence of product(1 - b_j dot u)^(-alpha_j).
    B indexed by actual rank/type basis row, columns atoms."""
    k=len(B)
    if rect is None:indices=[m for n in range(D+1)for m in compositions(n,k)]
    else:indices=sorted(product(*(range(x+1)for x in rect)),key=lambda m:(sum(m),m))
    zero=(0,)*k;G={zero:F(1)};L={};r=len(alpha)
    columns=list(zip(*B))
    for n in indices:
        z=sum(n)
        if not z:continue
        L[n]=multi_coeff(n)*sum((a*prod(x**i for x,i in zip(b,n))for a,b in zip(alpha,columns)),F(0))
        stats['log_moment_terms']+=r
        v=F(0)
        for m in product(*(range(i+1)for i in n)):
            if not any(m):continue
            v+=L[m]*G[tuple(i-j for i,j in zip(n,m))];stats['series_pairs']+=1
        G[n]=v/z
    stats['series_coefficients']=len(G)
    return G
def moments_via_series(B,K,alpha,rect,stats):
    n=sum(c for v,c in K);k=len(B);G=series(B,alpha,n,rect,stats)
    if rect is not None:return G[rect]*prod(factorial(x)for x in rect)/rising(sum(alpha),n)
    P=linear_product(K,k,stats)
    return sum((x*G[m]*prod(factorial(i)for i in m)for m,x in P.items()),F(0))/rising(sum(alpha),n)

def plans(K,alpha):
    r=len(alpha);n=sum(c for v,c in K);t=len(K);B,C,ops=rank_basis(K,r);k=len(B)
    # Coefficient work proxies from exact combinatorial table bounds,
    # not claimed CPU/GPU/time optimum. Rank setup is charged.
    I=comb(n+r-1,r-1);W=r*comb(n+r-1,r)+r*I
    nt=tuple(c for v,c in K);T=prod(c+1 for c in nt);U=prod((c+1)*(c+2)//2 for c in nt)
    S=comb(n+k,k);V=comb(n+2*k,2*k);O=comb(n+k-1,k-1)
    return {'atom':(max(2*I,r*(n+1)+I),W),'type':(3*T,U+r*t*T),'rank':(max(3*S,S+2*O),V+r*k*S+k*comb(n+k-1,k)+k*O)},B,C,ops

def integrate(K,alpha,mode='auto',max_coefficients=None,max_work_proxy=None):
    K=hk({tuple(map(F,v)):n for v,n in K});alpha=tuple(map(F,alpha));assert alpha and all(a>0 for a in alpha)
    if not K:return dict(status='exact',value=F(1),mode='empty',stats={})
    r=len(alpha);assert all(len(v)==r and all(x>=0 for x in v)and any(v)and n>0 for v,n in K)
    P,B,C,ops=plans(K,alpha);S=Counter(rank_elimination_ops=ops)
    choices=[a for a,(c,w)in P.items()if (max_coefficients is None or c<=max_coefficients)and (max_work_proxy is None or w+ops<=max_work_proxy)]
    if mode=='auto':mode=min(choices,key=lambda a:(P[a][1],P[a][0],a))if choices else None
    if mode not in choices:
        return dict(status='bounded',lower=prod(min(v)**n for v,n in K),upper=prod(max(v)**n for v,n in K),plans=P,stats=dict(S))
    if mode=='atom':z=exact_direct(K,alpha,S)
    elif mode=='type':z=moments_via_series(tuple(v for v,n in K),K,alpha,tuple(n for v,n in K),S)
    elif mode=='rank':z=moments_via_series(B,C,alpha,None,S)
    else:raise ValueError(mode)
    assert z>0
    return dict(status='exact',value=z,mode=mode,plans=P,rank=len(B),stats=dict(S))

class Engine:
    def __init__(self,atoms,weights,eta,cache_entries=None):
        D=defaultdict(F)
        for a,w in zip(atoms,weights):D[tuple(map(F,a))]+=F(w)
        assert len(atoms)==len(weights) and all(w>=0 for w in weights)and sum(D.values())==1
        self.atoms=tuple(sorted(a for a,w in D.items()if w));self.weights=tuple(D[a]for a in self.atoms);self.eta=F(eta)
        self.A=len(self.atoms[0]);assert self.A>=2 and self.eta>0 and all(len(a)==self.A and all(x>=0 for x in a)and sum(a)==1 for a in self.atoms)
        self.alpha=tuple(self.eta*w for w in self.weights);self.cache={};self.cache_entries=cache_entries;self.stats=Counter()
    def evidence(self,H,limits=None,alpha=None):
        K=hk(H);A=self.alpha if alpha is None else tuple(alpha);c=(K,A)
        if c in self.cache:return dict(status='exact',value=self.cache[c],mode='hit',stats={})
        Q=integrate(K,A,**({}if limits is None else limits));self.stats.update(Q['stats'])
        if Q['status']=='exact' and (self.cache_entries is None or len(self.cache)<self.cache_entries):self.cache[c]=Q['value']
        return Q
    def exact(self,H,alpha=None):
        R=self.evidence(H,alpha=alpha);assert R['status']=='exact';return R['value']
    def same_table(self,H,a,b):
        # Tagged rows' latent atom assignments j,j. Conditional CRP within
        # atom j has concentration alpha_j, so share-table probability
        # 1/(1+alpha_j) cancels the second rising factor.
        D=Counter(H);D[a]-=1;D[b]-=1;assert all(n>=0 for n in D.values())
        Z=self.exact(H);u=F(0)
        for j,l in enumerate(self.alpha):
            A=list(self.alpha);A[j]+=2
            u+=l*a[j]*b[j]*self.exact(D,A)
        return u/(rising(self.eta,2)*Z)

class Model:
    def __init__(self,atoms,weights,eta,track_evidence=True,cache_entries=None):
        self.E=Engine(atoms,weights,eta,cache_entries);self.H=Counter();self.rows={};self.scale=F(1)if track_evidence else None
    def open(self,q,row):
        assert q not in self.rows and row.group is None and len(row.beta)==self.E.A;self.rows[q]=row,(0,)*self.E.A
    def close(self,q):del self.rows[q]
    def changed(self,row,n,old=None):
        t,s=row_vector(row,n,self.E.atoms);H=Counter(self.H)
        if old is not None:
            u,c=row_vector(*old,self.E.atoms)
            if u is not None:
                H[u]-=1;assert H[u]>=0
                if not H[u]:del H[u]
            s/=c
        if t is not None:H[t]+=1
        return H,s
    def replace(self,q,row,n):
        n=tuple(n);assert row.group is None and len(row.beta)==self.E.A
        self.H,s=self.changed(row,n,self.rows.get(q));self.rows[q]=(row,n)
        if self.scale is not None:self.scale*=s
    def observe(self,q,y):
        a,n=self.rows[q];u=list(n);u[y]+=1;self.replace(q,a,u)
    def evidence(self):
        if self.scale is None:raise ValueError('past evidence not tracked')
        return self.scale*self.E.exact(self.H)
    def law(self,q):
        a,n=self.rows[q];Z=self.E.exact(self.H);P=[]
        for y in range(self.E.A):
            u=list(n);u[y]+=1
            try:H,s=self.changed(a,u,(a,n));P.append(s*self.E.exact(H)/Z)
            except Impossible:P.append(F(0))
        assert sum(P,F(0))==1
        return tuple(P)
    def law_bounds(self,q,limits,base=None):
        Q=self.E.evidence(self.H,limits)
        def lr(Q):return (Q['value'],Q['value'])if Q['status']=='exact'else (Q['lower'],Q['upper'])
        l,u=lr(Q);a,n=self.rows[q];P=[]
        for y in range(self.E.A):
            v=list(n);v[y]+=1
            try:H,s=self.changed(a,v,(a,n))
            except Impossible:P.append((F(0),F(0)));continue
            p,r=lr(self.E.evidence(H,limits));P.append((s*p/u if u else F(0),min(F(1),s*r/l)if l else F(1)))
        M=sum(a for a,b in P);assert M<=1<=sum(b for a,b in P)
        if base is not None:
            base=tuple(map(F,base));assert len(base)==self.E.A and all(x>=0 for x in base)and sum(base)==1
        return dict(intervals=tuple(P),TV_upper=1-M,approximation=None if base is None else tuple(l+(1-M)*v for (l,u),v in zip(P,base)))
    def same_table(self,q,r):
        assert q!=r;H=Counter(self.H);T=[];one=(F(1),)*len(self.E.atoms)
        for j in (q,r):
            t,s=row_vector(*self.rows[j],self.E.atoms)
            if t is None:t=one;H[t]+=1
            T.append(t)
        return self.E.same_table(H,*T)
    def closed(self):
        H=Counter(self.H)
        for row,n in self.rows.values():
            t,s=row_vector(row,n,self.E.atoms)
            if t is not None:
                H[t]-=1;assert H[t]>=0
                if not H[t]:del H[t]
        return H

def pack(M):
    E=M.E;r=len(E.atoms);out=b'FP1'+uvar(E.A)+uvar(r)+rat(E.eta)
    for a,w in zip(E.atoms,E.weights):out+=rat(w)+b''.join(rat(x)for x in a)
    H=M.closed();out+=uvar(len(H))
    for t,n in sorted(H.items()):out+=b''.join(rat(x)for x in t)+uvar(n)
    out+=uvar(len(M.rows))
    for q,(row,n)in sorted(M.rows.items()):
        assert isinstance(q,int)and q>=0
        out+=uvar(q)+b''.join(rat(x)for x in row.beta)+rat(row.share)+b''.join(uvar(x)for x in n)
    return out+(b'\x00'if M.scale is None else b'\x01'+rat(M.scale))
def unpack(b):
    if not b.startswith(b'FP1'):raise ValueError('magic')
    A,i=readvar(b,3);r,i=readvar(b,i);eta,i=readrat(b,i);atoms=[];weights=[]
    for j in range(r):
        w,i=readrat(b,i);weights.append(w);a=[]
        for y in range(A):x,i=readrat(b,i);a.append(x)
        atoms.append(tuple(a))
    M=Model(atoms,weights,eta,False)
    if tuple(atoms)!=M.E.atoms:raise ValueError('noncanonical atoms')
    n,i=readvar(b,i)
    for j in range(n):
        v=[]
        for k in range(r):x,i=readrat(b,i);v.append(x)
        c,i=readvar(b,i);v=tuple(v)
        if not c or not any(v)or sum(v)!=1 or len(set(v))==1 or v in M.H:raise ValueError('noncanonical closed type')
        M.H[v]=c
    n,i=readvar(b,i)
    for j in range(n):
        q,i=readvar(b,i);beta=[];m=[]
        if q in M.rows:raise ValueError('duplicate address')
        for y in range(A):x,i=readrat(b,i);beta.append(x)
        w,i=readrat(b,i)
        for y in range(A):x,i=readvar(b,i);m.append(x)
        M.replace(q,Row(tuple(beta),w),m)
    flag=b[i];i+=1
    if flag==1:M.scale,i=readrat(b,i)
    elif flag:raise ValueError('flag')
    if i!=len(b):raise ValueError('trailing bytes')
    return M
