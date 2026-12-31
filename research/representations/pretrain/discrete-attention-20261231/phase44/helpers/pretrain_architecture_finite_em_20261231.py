"""Exact EM for finite-base unknown row sharing, discrete atom/weight
tickets and actual code acceptance; source-only constructed controls."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import prod,factorial,gcd
from pretrain_architecture_finite_share_20261231 import hk,plans,linear_product,compositions,multi_coeff,integrate
from pretrain_architecture_hierarchical_count_20261231 import Row,rising,uvar,readvar
from pretrain_architecture_partition_share_20261231 import rat,readrat
import random

def series_forward(B,alpha,N,rect,S):
    k=len(B);idx=([m for n in range(N+1)for m in compositions(n,k)]if rect is None else sorted(product(*(range(x+1)for x in rect)),key=lambda d:(sum(d),d)))
    z=(0,)*k;G={z:F(1)};H={};V={z:(F(1),)*len(alpha)};columns=list(zip(*B))
    for d in idx:
        n=sum(d)
        if not n:continue
        V[d]=tuple(multi_coeff(d)*prod(x**i for x,i in zip(b,d))for b in columns)
        H[d]=sum(a*x for a,x in zip(alpha,V[d]));v=F(0)
        for b in product(*(range(i+1)for i in d)):
            if not any(b):continue
            v+=H[b]*G[tuple(i-j for i,j in zip(d,b))];S['forward_pairs']+=1
        G[d]=v/n
    S['moment_coefficients']=len(idx);S['column_moment_entries']=len(idx)*len(alpha)
    return idx,G,H,V
def moments(K,alpha,mode='auto',table=True,mean=True):
    """Exact law plus E[pi_j|data] and/or expected actual table counts.
    Learned atom support/rank fixed during posterior E-step; derivative
    of unnormalized evidence wrt lambda, not differentiating the basis."""
    K=hk(dict(K));alpha=tuple(map(F,alpha));eta=sum(alpha);r=len(alpha);N=sum(n for _,n in K)
    if not K:return dict(Z=F(1),means=tuple(a/eta for a in alpha),tables=(F(0),)*r,mode='empty',stats={})
    P,B,C,ops=plans(K,alpha);S=Counter(rank_elimination_ops=ops)
    if mode=='auto':mode=min(P,key=lambda a:(P[a][1],P[a][0],a))
    if mode=='atom':
        Q=linear_product(K,r,S);R=[];T=[]
        for a in alpha:
            q=[F(1)];t=[F(0)]
            for i in range(N):q.append(q[-1]*(a+i));t.append(t[-1]+a/(a+i))
            R.append(q);T.append(t)
        Z=F(0);U=[F(0)]*r;V=[F(0)]*r
        for d,c in Q.items():
            z=c*prod(q[i]for q,i in zip(R,d));Z+=z
            if mean:
                for j,a in enumerate(alpha):U[j]+=z*(a+d[j])/(eta+N)
            if table:
                for j in range(r):V[j]+=z*T[j][d[j]]
        assert Z>0
        return dict(Z=Z/rising(eta,N),means=tuple(x/Z for x in U),tables=tuple(x/Z for x in V),mode=mode,stats=dict(S))
    if mode=='type':
        B=tuple(v for v,n in K);rect=tuple(n for v,n in K);O={rect:F(prod(factorial(n)for n in rect))}
    elif mode=='rank':
        rect=None;Q=linear_product(C,len(B),S);O={d:x*prod(factorial(n)for n in d)for d,x in Q.items()}
    else:raise ValueError(mode)
    idx,G,H,V=series_forward(B,alpha,N,rect,S);Z=sum(x*G[d]for d,x in O.items());assert Z>0
    U=[F(0)]*r;T=[F(0)]*r
    if mean:
        # Mark one pi_j via Dir shift. Shared correlation with geometric
        # series coefficient of (1-L_j dot u)^(-1).
        M=defaultdict(F)
        for d,x in O.items():
            for b in product(*(range(i+1)for i in d)):
                M[b]+=x*G[tuple(i-j for i,j in zip(d,b))];S['marked_pairs']+=1
        for b,z in M.items():
            for j,x in enumerate(V[b]):U[j]+=z*x
        U=[a*x/((eta+N)*Z)for a,x in zip(alpha,U)]
    if table:
        # Reverse adjoint of unnormalized Z0=Σ O_d G_d.
        A=defaultdict(F,O);D=defaultdict(F)
        for d in reversed(idx):
            n=sum(d);a=A[d]
            if not n or not a:continue
            a/=n
            for b in product(*(range(i+1)for i in d)):
                if not any(b):continue
                c=tuple(i-j for i,j in zip(d,b));A[c]+=a*H[b];D[b]+=a*G[c];S['reverse_pairs']+=1
        for b,z in D.items():
            for j,x in enumerate(V[b]):T[j]+=z*x
        T=[a*x/Z for a,x in zip(alpha,T)]
    if mean:assert all(x>=0 for x in U)and sum(U)==1
    if table:assert all(x>=0 for x in T)and 0<sum(T)<=N
    return dict(Z=Z/rising(eta,N),means=tuple(U),tables=tuple(T),mode=mode,stats=dict(S))

def row_values(records,atoms):
    R=[];S=F(1)
    for row,n in records:
        v=tuple(prod(rising(b+row.share*x,k)for b,x,k in zip(row.beta,a,n))/rising(row.kappa,sum(n))for a in atoms)
        z=sum(v);assert z>0
        R.append(tuple(x/z for x in v));S*=z
    return tuple(R),S

def posterior(records,atoms,weights,eta):
    """All observed row instances retained, including constant likelihood
    vectors: fixed complete latent schema across atom changes."""
    V,S0=row_values(records,atoms);H=Counter(V);A=tuple(eta*w for w in weights)
    full=moments(hk(H),A,table=True,mean=False);z=full['Z'];stats=Counter(full['stats']);modes=Counter((full['mode'],));G={}
    for v in H:
        H[v]-=1;Q=moments(hk(H),A,table=False,mean=True);H[v]+=1
        G[v]=tuple(x*y*Q['Z']/z for x,y in zip(v,Q['means']))
        assert sum(G[v])==1 and all(x>=0 for x in G[v])
        stats.update(Q['stats']);modes[Q['mode']]+=1
    return dict(likelihood=S0*z,gamma=tuple(G[v]for v in V),tables=full['tables'],stats=dict(stats),modes=dict(modes))
def likelihood(records,atoms,weights,eta):
    V,s=row_values(records,atoms);Q=integrate(hk(Counter(V)),tuple(eta*w for w in weights))
    assert Q['status']=='exact';return s*Q['value']

class LogLimit(Exception):pass
def combine(D,k,e):
    if k>1 and e:
        D[k]+=e
        if not D[k]:del D[k]
def coprime_factors(A,B):
    D=defaultdict(F)
    for src,sgn in ((A,1),(B,-1)):
        for p,w in src:
            p=F(p);w=F(w)*sgn;assert p>0
            combine(D,p.numerator,w);combine(D,p.denominator,-w)
    while True:
        L=list(D);found=False
        for i,a in enumerate(L):
            for b in L[i+1:]:
                g=gcd(a,b)
                if g==1:continue
                x=D.pop(a);y=D.pop(b)
                combine(D,g,x+y);combine(D,a//g,x);combine(D,b//g,y);found=True;break
            if found:break
        if not found:return dict(D)
def log_unit(x,n):
    # x in [1,2], rational positive. Exact atanh partial+tail.
    t=(x-1)/(x+1);z=t;s=F(0);tt=t*t
    for j in range(n):s+=2*z/(2*j+1);z*=tt
    return s,s+2*z/((2*n+1)*(1-tt))
def log_int(x,n):
    k=x.bit_length()-1;a,b=log_unit(F(x,1<<k),n);u,v=log_unit(F(2),n);return a+k*u,b+k*v
def compare(A,B,stats,max_terms=None):
    D=coprime_factors(A,B);stats['marginal_comparisons']+=1
    if not D:stats['exact_ties']+=1;return 0
    n=1
    while True:
        if max_terms is not None and n>max_terms:raise LogLimit()
        lo=F(0);hi=F(0)
        for a,e in D.items():
            l,u=log_int(a,n);lo+=e*(l if e>0 else u);hi+=e*(u if e>0 else l)
            stats['log_series_terms']+=2*n
        if lo>0:return 1
        if hi<0:return -1
        n*=2
def greedy(D,lower,marginal,stats,max_terms=None):
    x=list(lower);assert sum(x)<=D
    for _ in range(D-sum(x)):
        best=None;value=None
        for y,k in enumerate(x):
            v=marginal(y,k)
            if best is None or compare(v,value,stats,max_terms)>0:best=y;value=v
        x[best]+=1;stats['ticket_steps']+=1
    return tuple(x)
def atom_step(records,gamma,D,stats,max_terms=None):
    A=len(records[0][0].beta);lo=[0]*A
    for (row,n),w in zip(records,gamma):
        if w:
            for y,k in enumerate(n):
                if k and not row.beta[y] and row.share:lo[y]=1
    def marginal(y,k):
        return tuple((rising(row.beta[y]+row.share*F(k+1,D),n[y])/rising(row.beta[y]+row.share*F(k,D),n[y]),w)
                    for (row,n),w in zip(records,gamma)if w and n[y]and row.share)
    return greedy(D,lo,marginal,stats,max_terms)
def weight_step(tables,D,stats,max_terms=None):
    return greedy(D,[1]*len(tables),lambda j,k:((F(k+1,k),tables[j]),),stats,max_terms)

def canonical(atoms,weights):
    H=defaultdict(int)
    for a,w in zip(atoms,weights):
        if w:H[tuple(a)]+=w
    return tuple(sorted(H)),tuple(H[a]for a in sorted(H))
def pack(atoms,weights,Dg,Dw,eta):
    A=len(atoms[0]);assert all(sum(a)==Dg and len(a)==A and all(x>=0 for x in a)for a in atoms)
    assert sum(weights)==Dw and all(w>0 for w in weights)and len(weights)==len(atoms)
    atoms,weights=canonical(atoms,weights);r=len(atoms)
    return b'FW1'+uvar(A)+uvar(r)+uvar(Dg)+uvar(Dw)+rat(eta)+b''.join(uvar(x)for a in atoms for x in a[:-1])+b''.join(uvar(w)for w in weights[:-1])
def unpack(b):
    if not b.startswith(b'FW1'):raise ValueError('magic')
    A,i=readvar(b,3);r,i=readvar(b,i);Dg,i=readvar(b,i);Dw,i=readvar(b,i);eta,i=readrat(b,i);atoms=[];weights=[]
    for j in range(r):
        a=[]
        for k in range(A-1):x,i=readvar(b,i);a.append(x)
        a.append(Dg-sum(a));assert min(a)>=0;atoms.append(tuple(a))
    for j in range(r-1):w,i=readvar(b,i);weights.append(w)
    weights.append(Dw-sum(weights));assert min(weights)>0 and i==len(b)
    return tuple(atoms),tuple(weights),Dg,Dw,eta
def rationals(atoms,weights,Dg,Dw):return tuple(tuple(F(x,Dg)for x in a)for a in atoms),tuple(F(w,Dw)for w in weights)
def fit(records,atoms,weights,Dg,Dw,eta,iterations,max_terms=None):
    atoms,weights=canonical(atoms,weights);old=pack(atoms,weights,Dg,Dw,eta);a,w=rationals(atoms,weights,Dg,Dw)
    z=likelihood(records,a,w,eta);stats=Counter();hist=[];stop='iteration_budget'
    for i in range(iterations):
        Q=posterior(records,a,w,eta);assert Q['likelihood']==z;stats.update(Q['stats'])
        try:
            q=tuple(atom_step(records,[v[j]for v in Q['gamma']],Dg,stats,max_terms)for j in range(len(w)))
            p=weight_step(Q['tables'],Dw,stats,max_terms)
        except LogLimit:stop='unresolved_log_order';break
        q,p=canonical(q,p);b=pack(q,p,Dg,Dw,eta);A,W=rationals(q,p,Dg,Dw);t=likelihood(records,A,W,eta)
        assert t>=z # Exact EM theorem, including potential identical atom collapse.
        if t/z<F(2)**(8*(len(b)-len(old))):stop='wire_price';break
        hist.append((t/z,len(b),len(q)))
        if b==old:stop='fixed_point';break
        if t==z and len(b)==len(old):stop='tied_net';break
        atoms,weights=q,p;a,w=A,W;old=b;z=t
    return dict(checkpoint=old,likelihood=z,stats=dict(stats),history=hist,stop=stop)
