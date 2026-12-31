"""Exact finite offered neutral reversible cover acquisition.
Cocycle operation contexts learned from unlabelled raw prefix closure in
canonical tree gauge; arbitrary positive clone-only/full relation weights
with actual wire. No universal raw global claim without oracle+fee proof.
"""
from positional_reversible_cover import *

class CoverLedger:
    def __init__(self,L,T,old,trace,cocycle):
        self.L=L;self.old=old;self.B=L.B;self.C=cocycle;self.r=cocycle.r;self.D=[]
        Q,Z,E=context_trie(T,old.library)
        for a,k,b in Q.edges:
            if cocycle.delta_id(k)[trace.states[a]]!=trace.states[b]:raise ValueError('cocycle trace')
        ret=0
        for j,(w,m,path)in enumerate(zip(L.docs,L.weights,T.paths)):
            pr=tuple(Z[i]*self.r+trace.states[i]for i in path[:-1])
            X=Document(j,w,m,L.old,pr,ret,L.base,self.B,event_base=lambda d,i,y:1/L.D[d].inv[i])
            self.D.append(X);ret+=X.matches
        self.B.retain(ret)
        self.oldmask=tuple(sum(1<<(a*self.r+c)for c in range(self.r))for a in range(old.n))
        self.clonemask=tuple(sum(1<<(a*self.r+c)for a in range(old.n))for c in range(self.r))
    def raw(self,M):
        if M.old!=self.old or M.cocycle!=self.C:raise ValueError('cover structure')
        C={(a,b):t-M.default for a,b,t in M.changes};Q=defaultdict(list)
        for(a,b),v in C.items():Q[a].append((b,v))
        A={(a,b):t-self.old.default for a,b,t in self.old.changes};G=defaultdict(list)
        for(a,b),v in A.items():G[a].append((b,v))
        R=Counter();r=self.r
        def idx(p):return p if M.mode==1 else p%r
        def mask(p):return (1<<p)if M.mode==1 else self.clonemask[p]
        for D in self.D:
            V=[F(0)]*(D.n+1);V[-1]=F(1);g=M.g
            for i in reversed(range(D.n)):
                if not i:V[i]=V[i+1];continue
                p=D.pr[i];q=p//r;x=idx(p)
                d=self.old.s*D.den[i]+sum(v*D.moments(i,self.oldmask[k])for k,v in G.get(q,()))
                d=M.s*d+sum(v*D.moments(i,mask(k))for k,v in Q.get(x,()))
                if d<=0:raise ArithmeticError('cover reserve')
                y=F(0)
                for a,k,w,j,v in D.rows[i]:
                    z=M.s*(self.old.s*w+A.get((q,k//r),0))+C.get((x,idx(k)),0);assert z>=1
                    y+=z*v*V[j]
                V[i]=(1-g)*V[i+1]+g*y/d
                self.B.charge('cover raw rows',len(D.rows[i])+len(G.get(q,()))+len(Q.get(x,()))+1)
            atom(R,V[0],D.weight)
        return R

def cover_matrices(old,C,s,mode,tickets,cap,B):
    X=CoverModel(old,C,s,mode);n=X.n;w=wbits(n);p=len(X.prefix());N=n*n
    V=tuple(sorted(set(tickets)));D=X.default
    if not V or any(type(x)is not int or x<0 for x in V):raise ValueError('ticket menu')
    B.retain(N);J=tuple((a,b)for a in range(n)for b in range(n));A=tuple(t for t in V if t!=D);seen=set()
    if A:
        fee0=min(ul(x)for x in A);k0=0 if D in V else N
        for k in range(k0,N+1):
            if p+1+ul(k)+(2*w*k+7)//8+k*fee0>cap:break
            if not k:seen.add(());yield X;continue
            for cells in combinations(J,k):
                B.charge('cover sparse supports')
                for t in product(A,repeat=k):
                    B.charge('cover sparse tickets');E=tuple((a,b,x)for(a,b),x in zip(cells,t));Y=CoverModel(old,C,s,mode,E)
                    if Y.sparse_price()<=cap:seen.add(E);B.retain(len(seen));yield Y
    elif D in V and X.sparse_price()<=cap:seen.add(());yield X
    if p+1+N*min(ul(t)for t in V)<=cap:
        for t in product(V,repeat=N):
            B.charge('cover dense tickets');E=tuple((a,b,x)for(a,b),x in zip(J,t)if x!=D)
            if E in seen:continue
            Y=CoverModel(old,C,s,mode,E)
            if Y.dense_price()<=cap:yield Y

def old_raw(L,old,T):
    Q,Z,E=context_trie(T,old.library);P=defaultdict(dict)
    for a,c,b in T.edges:P[c][Z[a]]=Z[b]
    A=Trace(Z,tuple((c,tuple(sorted(R.items())))for c,R in sorted(P.items())),old.n,True)
    return StateLedger(L,T,A,old.library).raw(old)

def r1_upper(L,old,T):
    """Data-derived safe upper for every old-state-only donor relation
    at K=1 with strictly uniform underlying donor kernel. If all present
    state-conditioned next-byte donor rows agree at an observed prefix,
    any such positive W has fixed conditional output there; otherwise
    relax to saturated empirical. No handpicked witness/history."""
    if old.K!=1 or old.old.heads:return None
    Q,Z,E=context_trie(T,old.library);H=defaultdict(Counter);B0={}
    for j,(D,path)in enumerate(zip(L.D,T.paths)):
        for i,y in enumerate(D.w):
            h=path[i];H[h][y]+=D.weight;k=h,y;p=1/D.inv[i]
            if k in B0 and B0[k]!=p:raise ValueError('noncausal event ledger')
            B0[k]=p
    A=[[]for _ in range(T.n)]
    for a,c,b in T.edges:A[a].append((c,b))
    G=defaultdict(Counter);R=L.oracle().copy();fixed=0
    def dfs(a):
        nonlocal fixed
        if a in H:
            V=[tuple(sorted((c,F(v,sum(C.values())))for c,v in C.items()if v))for C in G.values()if sum(C.values())]
            if not V or all(v==V[0]for v in V):
                f=dict(V[0])if V else{};g=old.g if V else F(0);n=sum(H[a].values())
                for y,m in H[a].items():
                    q=(1-g)*B0[a,y]+g*f.get(y,0)
                    atom(R,q/F(m,n),m)
                fixed+=1
            L.B.charge('r1 fixed-prefix upper',len(V)+len(H[a])+1)
        for c,b in A[a]:
            G[Z[a]][c]+=1;dfs(b);G[Z[a]][c]-=1
            if not G[Z[a]][c]:del G[Z[a]][c]
    dfs(0)
    return fee(R,len(old.wire())),fixed

def min_effective_cover(old):
    # Every r>=2 cover with nondefault effective refinement pays CVC1
    # >=9B, nondefault pair table>=4B, role mode byte and actual framing.
    return 4+len(field(old.wire()))+1+9+1+1+4

def fit(L,old,byte_cap=None,tickets=(0,1,2),scales=(1,),maxr=None,equalities=(),inequalities=()):
    tickets=tuple(tickets);scales=tuple(scales);equalities=tuple(equalities);inequalities=tuple(inequalities)
    if L.old!=old.old:raise ValueError('same underlying proper base')
    B=L.B;T=Trie(L.docs,B);R0=old_raw(L,old,T);paid0=fee(R0,len(old.wire()));O=L.oracle()
    U=enclosure(bag_add(O,minus(R0)),16)[1]
    cap=max(len(old.wire()),len(old.wire())+(max(0,-(-U.numerator//U.denominator))-1)//8)
    if byte_cap is not None:cap=min(cap,byte_cap)
    if cap<len(old.wire()):raise ValueError('cap excludes OFF')
    r1=r1_upper(L,old,T);minfee=min_effective_cover(old)
    a,b=1,T.n+1
    while b-a>1:
        q=(a+b)//2
        if(q-1)*wbits(q)<=8*cap:a=q
        else:b=q
    bound=a if maxr is None else min(a,maxr)
    best=old;paid=paid0;complete=True;cert=None;traces_n=raw_n=groups=libref=0;r=1
    try:
        for r in range(1,bound+1):
            for A0 in clone_traces(T,old.library,r,r,equalities,inequalities,B):
                traces_n+=1;C,S=min_cocycle(old.library,A0,B);groups+=S['groups'];libref+=int(not S['complete'])
                D=CoverLedger(L,T,old,A0,C)
                for s in scales:
                    for mode in (0,1):
                        for Y0 in cover_matrices(old,C,s,mode,tickets,cap,B):
                            Y=CoverModel.read(Y0.wire(),old);R=D.raw(Y);raw_n+=1;v=fee(R,len(Y.wire()))
                            if cmp(v,paid,B)>0:best,paid=Y,v
                            if r>=2 and len(Y.wire())==minfee and cmp(R,O,B)==0 and cmp(v,paid0,B)>0 and r1 is not None and cmp(v,r1[0],B)>=0:
                                cert='global covered raw oracle at minimum r>=2 fee; all r1 bounded from raw';break
                        if cert:break
                    if cert:break
                if cert:break
            if cert:break
    except(Refuse,MemoryError,RecursionError):complete=False
    if libref and not cert:complete=False
    upper=max(enclosure(paid0)[1],enclosure(fee(O,minfee))[1],
              enclosure(r1[0]if r1 is not None else fee(O,len(old.wire())))[1])
    if cert or complete:upper=enclosure(paid)[1]
    return best,dict(upper_paid_bits=str(upper),complete=complete or bool(cert),global_certificate=cert,offered_complete=complete and not cert,observed_prefixes=T.n,actual_clone_bound=bound,visited_r=r,clone_traces=traces_n,operation_groups=groups,operation_refusals=libref,raw_profiles=raw_n,min_effective_fee=minfee,r1_fixed_prefixes=None if r1 is None else r1[1],r1_upper_paid_bits=None if r1 is None else str(enclosure(r1[0])[1]),paid_gain=tuple(map(str,enclosure(bag_add(paid,minus(paid0))))),cap=cap,**B.report())
