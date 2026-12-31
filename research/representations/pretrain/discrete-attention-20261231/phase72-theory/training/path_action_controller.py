"""PAC1 exact causal-path action-map birth from endpoint observations only.

Smallest nontrivial deterministic state controller has all four Boolean
transformations, not a chosen arithmetic operation. Lexical actions shared
across every path occurrence. Proper finite answer overlay on positive base.
No corpus or one-edge labels.
"""
from operator_syntax import put,get,field,readfield,pack,unpack,Refuse
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict,Counter
from itertools import product
from time import perf_counter
from math import gcd
from numbers import Rational

def ul(x):return len(put(x))
def action(a,s):
    if a==0:return s
    if a==1:return s^1
    if a in(2,3):return a-2
    raise ValueError('two-state action')
def endpoint(path,A):
    s=0
    for k in path:s=action(A.get(k,0),s)
    return s

def flatten_features(path,features):
    """Actual declared feature-action composition within each edge in
    canonical key order; edge sequence remains directed and chronological.
    Alternative caller categorical edge key is an independent representation.
    """
    return tuple(k for e in path for k in sorted(set(features(e))))

def actionwire(A):
    R=tuple(sorted(A.items()))
    if any(not isinstance(k,bytes)or not k or type(a)is not int or a not in(1,2,3)for k,a in R):raise ValueError('nonidentity lexical action')
    z=put(len(R))+b''.join(field(k)for k,a in R)
    V=tuple(a for k,a in R)
    if not R:return z+b'\0'
    if len(set(V))==1:return z+bytes([V[0]])
    return z+b'\0'+pack(V,2)

def actionread(z,p):
    a=p;n,p=get(z,p);K=[]
    for _ in range(n):k,p=readfield(z,p);K.append(k)
    m=z[p];p+=1
    if m:V=(m,)*n
    else:V,p=unpack(z,p,n,2)
    A=dict(zip(K,V))
    if len(A)!=n or actionwire(A)!=z[a:p]:raise ValueError('canonical action map')
    return A,p

def reduced_row(b,T):
    if type(b)is not int or b<1 or any(type(k)is not int or k<0 for k in T)or not 0<sum(T)<1<<b:raise ValueError('positive dyadic reserved categorical overlay')
    T=tuple(T)
    while not any(k&1 for k in T):
        b-=1;T=tuple(k>>1 for k in T)
    return b,T

def rowwire(b,T):
    b,T=reduced_row(b,T);C=len(T);I=tuple(i for i,k in enumerate(T)if k);P=put(b);z0=P+b'\0'+pack(T,b);z1=P+b'\1'+put(len(I))+b''.join(put(i)+put(T[i])for i in I)
    z2=P+b'\2'+pack(tuple(int(i in I)for i in range(C)),1)+pack(tuple(T[i]for i in I),b)
    return min((z0,z1,z2),key=lambda z:(len(z),z))
def rowread(z,p,C):
    a=p;b,p=get(z,p);m=z[p];p+=1
    if m==0:T,p=unpack(z,p,C,b)
    elif m==1:
        n,p=get(z,p);T=[0]*C;j=-1
        for _ in range(n):
            i,p=get(z,p);k,p=get(z,p)
            if not j<i<C or not k:raise ValueError('sparse overlay')
            T[i]=k;j=i
        T=tuple(T)
    elif m==2:
        I,p=unpack(z,p,C,1);V,p=unpack(z,p,sum(I),b);j=iter(V);T=tuple(next(j)if v else 0 for v in I)
    else:raise ValueError('overlay mode')
    if rowwire(b,T)!=z[a:p]:raise ValueError('canonical overlay')
    return b,T,p

@dataclass(frozen=True)
class Model:
    base:bytes
    C:int
    actions:dict
    bits:int=0
    tickets:tuple=()
    def wire(self):
        # State0 globally absorbing when only id/reset0; gate OFF has
        # exactly base bytes, irrespective of hidden unused actions.
        if not self.tickets or not sum(self.tickets)or not any(a in(1,3)for a in self.actions.values()):return self.base
        if len(self.tickets)!=self.C or self.C<2:raise ValueError('output alphabet')
        return b'PAC1'+field(self.base)+put(self.C)+actionwire(self.actions)+rowwire(self.bits,self.tickets)
    @classmethod
    def read(cls,z,base,C):
        if z==base:return cls(base,C,{})
        if z[:4]!=b'PAC1':raise ValueError('path controller magic')
        B,p=readfield(z,4);n,p=get(z,p);A,p=actionread(z,p);b,T,p=rowread(z,p,C)
        if B!=base or n!=C:raise ValueError('base binding')
        M=cls(base,C,A,b,T)
        if p!=len(z)or M.wire()!=z:raise ValueError('canonical path controller')
        return M
    def law(self,B,paths):
        B=tuple(F(x)for x in B)
        if len(B)!=self.C or min(B)<=0 or sum(B)!=1:raise ValueError('proper positive base')
        if not self.tickets or not sum(self.tickets)or not any(a in(1,3)for a in self.actions.values())or not paths:return B
        if any(not isinstance(w,Rational)or isinstance(w,bool)or w<=0 for w,p in paths):raise ValueError('positive exact path weights')
        e=sum(F(w)*endpoint(p,self.actions)for w,p in paths)/sum(F(w)for w,p in paths);D=1<<self.bits;K=sum(self.tickets)
        return tuple((1-e*F(K,D))*v+e*F(k,D)for v,k in zip(B,self.tickets))

class Data:
    def __init__(self,rows,C):
        self.C=C;self.keys=set();P={};W=[];self.obs=[]
        for masses,y,paths,n in rows:
            masses=tuple(masses)
            if any(not isinstance(x,Rational)or isinstance(x,bool)for x in masses)or type(y)is not int:raise ValueError('exact rational anchor/label')
            B=tuple(F(x)for x in masses);s=sum(B)
            if len(B)!=C or min(B)<=0 or not 0<=y<C or type(n)is not int or n<=0:raise ValueError('exact endpoint observation')
            B=tuple(x/s for x in B);R=Counter()
            for w,p in paths:
                if not isinstance(w,Rational)or isinstance(w,bool):raise ValueError('exact rational path weight')
                w=F(w);p=tuple(p)
                if w<=0 or any(not isinstance(k,bytes)or not k for k in p):raise ValueError('positive input-only path menu')
                if p not in P:P[p]=len(P);W.append(p)
                R[P[p]]+=w;self.keys.update(p)
            t=sum(R.values());I=tuple(sorted((j,w/t)for j,w in R.items()))
            self.obs.append((B,y,I,n))
        if C<2 or not self.obs:raise ValueError('nonempty output data')
        self.keys=tuple(sorted(self.keys));K={x:i for i,x in enumerate(self.keys)};self.raw_paths=tuple(W);self.paths=tuple(tuple(K[x]for x in p)for p in W);self.last=[{}for _ in self.keys]
        for j,p in enumerate(self.paths):
            for i,k in enumerate(p):self.last[k][j]=i
        self.path_tokens=sum(map(len,self.paths));self.weight_records=sum(len(I)for B,y,I,n in self.obs)
    def signature(self,A):
        z=0
        for i,p in enumerate(self.raw_paths):z|=endpoint(p,A)<<i
        return z
    def occupancy(self,S):
        return tuple(sum(w for p,w in I if S>>p&1)for B,y,I,n in self.obs)
    def replay(self,M,budget=None):
        # Independent direct chronology on each distinct path, not the
        # linear/skeleton quotient. Then exact all-observation mixture.
        v=F(1)
        if M.wire()==M.base:return v
        if budget is not None:budget.take(self.path_tokens+self.weight_records)
        E=self.occupancy(self.signature(M.actions));den=1<<M.bits;K=sum(M.tickets)
        for (B,y,I,n),e in zip(self.obs,E):
            q=1+e*F(M.tickets[y]/B[y]-K,den)
            v=v*q**n if budget is None else budget.powmul(v,q,n)
        return v/F(1<<(8*(len(M.wire())-len(M.base))))

class Budget:
    def __init__(self,work=None,records=None,deadline=float('inf'),bits=None):
        self.cap=work;self.record_cap=records;self.deadline=deadline;self.bits=bits;self.work=0;self.peak=0
    def take(self,n=1):
        self.work+=n
        if self.cap is not None and self.work>self.cap:raise Refuse('named path/controller work')
        if perf_counter()>=self.deadline:raise Refuse('path/controller deadline')
    def rec(self,n):
        self.peak=max(self.peak,n)
        if self.record_cap is not None and n>self.record_cap:raise Refuse('named path/controller records')
    def powmul(self,P,Q,n=1):
        if self.bits is not None and P.numerator.bit_length()+P.denominator.bit_length()+n*(Q.numerator.bit_length()+Q.denominator.bit_length())>self.bits:raise Refuse('exact product operand cap')
        self.take();return P*Q**n

def keyfee(D,i):return len(field(D.keys[i]))

def skeletons(D,B,stats,allowed_reset=True):
    """All canonical reset sets: every selected reset is the last
    reset on some actual path. Adding keys only moves last position
    later, so a shadowed reset can never reappear in any extension.
    """
    n=len(D.keys);P=len(D.paths);Q=[((),(-1,)*P,0)]
    while Q:
        R,L,j=Q.pop();stats['skeletons']+=1;B.take();yield R,L
        if not allowed_reset:continue
        for k in range(n-1,j-1,-1):
            B.take(len(D.last[k]));V=list(L)
            for p,i in D.last[k].items():V[p]=max(V[p],i)
            V=tuple(V)
            if V==L:stats['shadow_pruned']+=1;continue
            A=R+(k,);N={D.paths[p][i]for p,i in enumerate(V)if i>=0}
            if set(A)!=N:stats['shadow_pruned']+=1;continue
            Q.append((A,V,k+1));B.rec(len(Q)*max(1,P))

def quotient_columns(D,R,L,B):
    """Actual endpoint bitset columns. Last-reset-value masks are
    disjoint/nonzero, so quotient reduction uses one pivot per reset.
    """
    n=len(D.keys);S=[0]*n;V={k:0 for k in R}
    for p,(path,l)in enumerate(zip(D.paths,L)):
        if l>=0:V[path[l]]|=1<<p
        z=0
        for k in path[l+1:]:z^=1<<k;B.take()
        while z:
            t=z&-z;k=t.bit_length()-1;S[k]|=1<<p;z^=t;B.take()
    if any(not x for x in V.values()):raise AssertionError('canonical last reset')
    piv={k:v&-v for k,v in V.items()}
    def norm(x):
        for k,v in V.items():
            if x&piv[k]:x^=v
        return x
    U={};Rset=set(R)
    for k,c in enumerate(S):
        if k in Rset:continue
        q=norm(c);B.take(len(V)+1)
        if not q:continue # removable, reset labels absorb
        if q not in U or (keyfee(D,k),D.keys[k])<(keyfee(D,U[q]),D.keys[U[q]]):U[q]=k
    return S,V,U

def pareto(A):
    keep={};v=None
    for n,(c,K)in sorted(A.items()):
        if v is None or c<v:keep[n]=(c,K);v=c
    return keep

def syndrome_dp(D,R,U,B):
    """Exact Pareto min key field fees at each quotient syndrome
    and selected count; count/header/packed-action tariff monotone.
    """
    A={0:{0:(0,())}};peak=1
    for q,k in sorted(U.items()):
        B.take();T={x:v.copy()for x,v in A.items()}
        for x,V in A.items():
            Z=T.setdefault(x^q,{})
            for n,(c,K)in V.items():
                B.take();v=(c+keyfee(D,k),K+(k,));j=n+1
                if j not in Z or v<Z[j]:Z[j]=v
        A={x:pareto(V)for x,V in T.items()};m=sum(map(len,A.values()));peak=max(peak,m);B.rec(m)
    resetfee=sum(keyfee(D,k)for k in R)
    out={}
    for q,V in A.items():
        def cost(v):
            n,(c,K)=v;t=n+len(R);return resetfee+c+ul(t)+1+(0 if not R else (2*t+7)//8),K
        out[q]=min(V.items(),key=cost)[1][1]
    return out,peak

def action_bank(D,B,*,allow_reset=True,method='algebra'):
    """Min actual action-wire representative for every FIT occupancy
    signature in complete declared two-state action menu, or partial.
    Distinct raw keys may alias on observed paths only (not future law).
    """
    stats=dict(skeletons=0,shadow_pruned=0,quotient_columns=0,local_syndromes=0,endpoint_offers=0,peak_syndrome_records=0,direct_assignments=0);bank={};complete=True;reason=None
    def offer(S,A):
        stats['endpoint_offers']+=1;B.take(D.weight_records+1);e=D.occupancy(S)
        if not any(e):return
        wire=actionwire(A);old=bank.get(e)
        if old is None or (len(wire),wire)<(len(old[0]),old[0]):bank[e]=(wire,A)
        B.rec(len(bank)*max(1,len(D.obs)))
    try:
        if method=='direct':
            codes=(0,1,2,3)if allow_reset else(0,1)
            for V in product(codes,repeat=len(D.keys)):
                B.take(D.path_tokens+1);stats['direct_assignments']+=1;A={k:a for k,a in zip(D.keys,V)if a};offer(D.signature(A),A)
        elif method=='algebra':
            for R,L in skeletons(D,B,stats,allow_reset):
                cols,V,U=quotient_columns(D,R,L,B);stats['quotient_columns']+=len(U);Q,h=syndrome_dp(D,R,U,B);stats['peak_syndrome_records']=max(stats['peak_syndrome_records'],h);stats['local_syndromes']+=len(Q)
                for K in Q.values():
                    z=0
                    for k in K:z^=cols[k]
                    for bits in product((0,1),repeat=len(R)):
                        B.take(len(R)+len(K)+1);S=z;A={D.keys[k]:1 for k in K}
                        for k,v in zip(R,bits):
                            A[D.keys[k]]=2+v
                            if v:S^=V[k]
                        offer(S,A)
                # Uniform reset action representation is included among
                # q=0 (zero swaps) patterns above. Mixed generic price
                # minimization and permutation-only uniform both exact.
        else:raise ValueError('action enumeration method')
    except Refuse as e:complete=False;reason=str(e)
    return bank,dict(complete=complete,reason=reason,occupancy_classes=len(bank),method=method,allow_reset=allow_reset,**stats)

def min_fee(base,C,A):
    return min(len(Model(base,C,A,1,tuple(int(i==j)for i in range(C))).wire())-len(base)for j in range(C))

def occupancy_upper(D,e,A,base,B):
    """Concavity at gate OFF: exact signed endpoint credit per
    output ticket. If all <=0, all proper readouts are nonimproving.
    Otherwise independent target probability ceiling (positive bound).
    """
    G=[F(0)]*D.C;s=F(0);p=F(1)
    for (b,y,I,n),v in zip(D.obs,e):
        if not v:continue
        B.take();s+=n*v;G[y]+=n*v/b[y]
    G=tuple(x-s for x in G)
    if max(G)<=0:return F(1),G
    for (b,y,I,n),v in zip(D.obs,e):
        if v:p=B.powmul(p,1+v*(1/b[y]-1),n)
    return p/F(1<<(8*min_fee(base,D.C,A))),G

def best_readout(D,e,A,base,bits,B,incumbent=F(1)):
    """Complete proper dyadic categorical overlay in declared widths.
    For fixed total ticket K, per-label likelihood separates, exact
    integer simplex occupancy DP with primitive odd and actual code.
    Plain maximizes raw at support count, sparse charges local IDs/
    ticket ULEBs; all three actual row modes covered.
    """
    C=D.C;P=[Counter()for _ in range(C)]
    for(b,y,I,n),v in zip(D.obs,e):
        if v:P[y][b[y],v]+=n
    best=None;score=incumbent;iters=leaves=0;complete=True;reason=None
    try:
        for b in sorted(set(bits)):
            if B.bits is not None and b>B.bits:raise Refuse('ticket denominator operand cap')
            den=1<<b
            for K in range(1,den):
                B.rec(C*(K+1));V=[]
                for y in range(C):
                    Z=[]
                    for k in range(K+1):
                        p=F(1)
                        for (q,v),n in P[y].items():p=B.powmul(p,1+v*F(k/q-K,den),n)
                        Z.append(p)
                    V.append(Z)
                for sparse in (0,1):
                    H={(0,0,0):(F(1),())}
                    for y in range(C):
                        Q={}
                        for (used,n,odd),(p,T)in H.items():
                            for k in range(K-used+1):
                                B.take();z=B.powmul(p,V[y][k]);s=used+k,n+int(k>0),odd|(k&1)
                                if sparse and k:z=B.powmul(z,F(1,1<<(8*(ul(y)+ul(k)))))
                                if s not in Q or z>Q[s][0]:Q[s]=z,T+(k,)
                        H=Q;B.rec(C*(K+1)+len(H));iters+=1
                    for (used,n,odd),(p,T)in H.items():
                        if used!=K or not odd:continue
                        M=Model(base,C,A,b,T);raw=F(1)
                        for y,k in enumerate(T):raw=B.powmul(raw,V[y][k])
                        p=B.powmul(raw,F(1,1<<(8*(len(M.wire())-len(base)))));leaves+=1
                        if p>score:score=p;best=M
    except Refuse as e0:complete=False;reason=str(e0)
    return best,score,dict(complete=complete,reason=reason,dp_iterations=iters,row_finalists=leaves)

def fit_bank(D,base,bits,bank,J,B):
    if not bits or any(type(b)is not int or b<1 for b in bits):raise ValueError('declared dyadic precision menu')
    t=perf_counter();deadline=B.deadline;work_cap=B.cap;best=Model(base,D.C,{});score=F(1);complete=J['complete'];solved=pruned=zero=0;H=[]
    # Exact input-dependent ordering by certified target ceiling; all
    # unfinished classes retain universal proper raw ceiling.
    try:
        Q=[]
        for e,(z,A)in bank.items():
            u,G=occupancy_upper(D,e,A,base,B)
            if max(G)<=0:zero+=1;continue
            if u<=score:pruned+=1;continue
            Q.append((u,e,A))
        Q.sort(key=lambda v:v[0],reverse=True)
        for u,e,A in Q:
            if u<=score:pruned+=1;continue
            X,p,R=best_readout(D,e,A,base,bits,B,score);solved+=1;H.append(R)
            if not R['complete']:complete=False
            if X is not None and p>score:
                X=Model.read(X.wire(),base,D.C)
                # Actual decoded full path law exact replay.
                q=D.replay(X,B)
                if q!=p:raise AssertionError('whole decoded path likelihood')
                best=X;score=q
            if not R['complete']and(perf_counter()>=deadline or(work_cap is not None and B.work>work_cap)):break
    except Refuse:complete=False
    ceiling=sum(n*(1+max(0,b[y].denominator.bit_length()-b[y].numerator.bit_length()))for b,y,I,n in D.obs)
    return best,score,dict(complete=complete,action_bank=J,zero_credit_classes=zero,bound_pruned=pruned,readout_solved=solved,readout=H,work=B.work,peak_named_records=B.peak,actual_bytes=len(best.wire()),universal_raw_gain_bits_upper=ceiling if not complete else None,seconds=perf_counter()-t,scope='declared raw feature map, deterministic 2-state actions and finite dyadic row tiers; fixed input-only path mixture; exact joint conditional paid if complete; no natural evidence or full RSS/wall')

def learn(D,base,bits,*,allow_reset=True,method='auto',work_cap=None,action_work_cap=None,record_cap=None,bit_cap=None,deadline=float('inf')):
    """Ordinary invocation chooses an admitted direct fallback if
    exact named work fits the declared action cap; otherwise use the
    structural algebra. Unlimited default uses algebra. Explicit
    method supports matched source controls, not a speed assumption.
    Separate action cap can leave known remaining work for readout.
    """
    t=perf_counter();cap=work_cap if action_work_cap is None else action_work_cap if work_cap is None else min(work_cap,action_work_cap)
    direct=(4 if allow_reset else 2)**len(D.keys)*(D.path_tokens+D.weight_records+2)
    chosen='direct'if method=='auto'and cap is not None and direct<=cap else'algebra'if method=='auto'else method
    A=Budget(cap,record_cap,deadline,bit_cap);bank,J=action_bank(D,A,allow_reset=allow_reset,method=chosen)
    B=Budget(work_cap,record_cap,deadline,bit_cap);B.work=A.work;B.peak=A.peak;X,s,H=fit_bank(D,base,bits,bank,J,B);H['total_seconds']=perf_counter()-t;H['direct_named_work']=direct;H['action_work']=A.work;H['selector']=chosen
    return X,s,H

