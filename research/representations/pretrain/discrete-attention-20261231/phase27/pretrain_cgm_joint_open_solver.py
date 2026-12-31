"""Exact joint shared opening of suffix-tree context rows.
Reference maximizes rational likelihood*2^-actual variable codec bits.
Independent of production single-head DP and training corpus.
"""
from fractions import Fraction as F
from collections import Counter
from itertools import product
from math import prod
from heapq import heappush,heappop

def cost(C,k):
    """C is context+descriptor overhead in BITS, not bytes."""
    assert C>=8 and k>=0
    return 16*k+C*(k>=1)+8*(k>=2)
def allocated(C,t,k):
    """Block relaxation with integer overhead allowance 0<=t<=C+8."""
    assert C>=8 and 0<=t<=C+8 and k>=0
    a=min(C,t);b=t-a
    return 16*k+a*(k>=1)+b*(k>=2)
def modes(C,t=None):
    """Exact min of two affine prices on integer Hamming count.
    tuple (intercept bits, slope bits), minimum over modes.
    """
    if t is None:t=C+8
    assert 0<=t<=C+8
    a=min(C,t);b=t-a;assert a>=b
    return tuple(dict.fromkeys(((0,16+a),(t,16))))
def factor(bits):return F(2)**(-bits)
def bytes_for_group(context,k):
    if not k:return 0
    n=len(context);assert n<=255 and 1<=k<=255
    desc=2*n+int(k==1);return n+(1 if desc<128 else 2)+2*k+int(k>=2)
def overhead(context):
    n=len(context);assert n<=255
    return 8*(n+(1 if 2*n<128 else 2))

def count_unary(domains,counts):
    """Exact CGM local observed-bit factor under a fixed proposed raw context trie.
    counts[v][h]=(n0,n1), i.e. raw evidence assigned to deepest CANDIDATE context.
    No corpus partitioning in this module.
    """
    out=[]
    for r in counts:
        d={}
        for h,(n0,n1) in r.items():
            assert isinstance(n0,int) and isinstance(n1,int) and min(n0,n1)>=0
            if n0+n1:
                d[h]=tuple(F(q,256)**n1*F(256-q,256)**n0 for q in domains[h])
        out.append(d)
    return out
def prefer(a,b):
    """Max mass, then smallest witness tuple; both pairs."""
    return a if (a[0]>b[0] or (a[0]==b[0] and a[1]<b[1])) else b

def transform(values,sizes,lines,log):
    """Max-times Hamming transform, O(#lines * axes * state cells).
    Values indexed by child label tuple. Return mass and child witness per parent tuple.
    """
    out={}
    S=len(values)
    for a,lam in lines:
        p=factor(lam);T={x:(q,x)for x,q in values.items()}
        for h,q in enumerate(sizes):
            if q==1:continue
            best={}
            for x,z in T.items():
                key=x[:h]+x[h+1:]
                best[key]=prefer(best[key],z)if key in best else z
            U={}
            for x,z in T.items():
                q,y=best[x[:h]+x[h+1:]]
                U[x]=prefer(z,(p*q,y))
            T=U;log['axis_cells']+=S
        v=factor(a)
        for x,(q,y) in T.items():
            w=(v*q,y);out[x]=prefer(out[x],w)if x in out else w
        log['mode_output_cells']+=S
    return out

class Problem:
    def __init__(self,parents,domains,unary,C):
        self.parents=tuple(parents);self.N=len(parents);self.H=len(domains)
        assert self.N and parents[0]==-1 and len(C)==self.N==len(unary)
        self.domains=tuple(tuple(q)for q in domains)
        assert all(q and len(set(q))==len(q)for q in self.domains)
        # Internal labels are indices; wire labels remain the actual domain entries.
        self.sizes=tuple(map(len,self.domains));self.U=[];self.C=tuple(C)
        self.ch=[[]for _ in parents]
        for v in range(1,self.N):
            assert 0<=parents[v]<v and isinstance(C[v],int) and C[v]>=8
            self.ch[parents[v]].append(v)
        for r in unary:
            d={}
            for h,z in r.items():
                assert 0<=h<self.H and len(z)==self.sizes[h]
                z=tuple(map(F,z));assert all(x>=0 for x in z)
                if any(x!=1 for x in z):d[h]=z
            self.U.append(d)
        self.A=[set(x)for x in self.U]
        for v in range(self.N-1,0,-1):self.A[parents[v]].update(self.A[v])
        self.active=tuple(sorted(self.A[0]))
    def default_shares(self):
        """Exact balanced integer split by ACTUAL active heads, not prior."""
        out=[{}for _ in self.parents]
        for v in range(1,self.N):
            k=len(self.A[v])
            if k:
                a,b=divmod(self.C[v]+8,k)
                out[v]={h:a+int(i<b)for i,h in enumerate(sorted(self.A[v]))}
        return out
    def validate_shares(self,S):
        assert len(S)==self.N
        for v in range(1,self.N):
            assert set(S[v])<=self.A[v]
            assert all(isinstance(x,int)and x>=0 for x in S[v].values())
            assert sum(S[v].values())<=self.C[v]+8
    def block_cells(self,b):
        return sum(prod(self.sizes[h]for h in b if h in a)for a in self.A)
    def cells(self,partition):return sum(self.block_cells(b)for b in partition)
    def validate_partition(self,P):
        assert all(b and tuple(sorted(b))==tuple(b)for b in P)
        q=[h for b in P for h in b]
        assert len(q)==len(set(q)) and set(q)==set(self.active)
    def partition(self,max_cells):
        """Coarsen under declared capacity of reference DP table CELLS.
        Good modes may still use large rational limbs/backpointers; this is not RAM cap.
        Structural shared charge exposure per extra cell is a heuristic, not prior.
        """
        P=[(h,)for h in self.active];n=self.cells(P);assert n<=max_cells
        while True:
            cand=[]
            for i,a in enumerate(P):
                for j in range(i+1,len(P)):
                    b=P[j];z=tuple(sorted(a+b))
                    m=self.block_cells(z)-self.block_cells(a)-self.block_cells(b)
                    if n+m>max_cells:continue
                    exposure=sum(self.C[v]+8 for v in range(1,self.N)if self.A[v].intersection(a) and self.A[v].intersection(b))
                    if not exposure:continue # no shared group interaction at any node
                    # Free/nonpositive cell growth first, else exposure per added cell.
                    key=(m<=0,F(exposure,1 if m<=0 else m),-m,tuple(-h for h in z))
                    cand.append((key,i,j,z,m))
            if not cand:break
            _,i,j,z,m=max(cand);P[i]=z;P.pop(j);n+=m
        self.validate_partition(P);return tuple(P)
    def _states(self,A):
        return product(*(range(self.sizes[h])for h in A))
    def _block(self,b,S,fixed):
        """Exact block tree DP with grouped unknown costs and affine fixed modes."""
        a=[tuple(h for h in b if h in z)for z in self.A]
        V=[None]*self.N;M=[None]*self.N;log=Counter()
        K={v:tuple(a[self.parents[v]].index(h)for h in a[v])for v in range(1,self.N)}
        for v in range(self.N-1,-1,-1):
            rows={}
            A=a[v]
            for x in self._states(A):
                z=F(1)
                for h,q in zip(A,x):
                    if h in self.U[v]:z*=self.U[v][h][q]
                for u in self.ch[v]:
                    y=tuple(x[i]for i in K[u]);z*=M[u][y][0];log['child_projections']+=1
                rows[x]=z
            V[v]=rows;log['state_cells']+=len(rows)
            if v:
                if v in fixed:
                    _,lam=fixed[v];lines=((0,lam),)
                else:
                    t=sum(S[v].get(h,0)for h in b);lines=modes(self.C[v],t)
                # Empty active axis implies all inheritance; exact penalty0 for
                # unknown modes (max lines includes0), fixed intercept outside.
                M[v]=transform(rows,tuple(self.sizes[h]for h in A),lines,log)
        w,x=None,None
        for y,z in V[0].items():
            w,x=prefer((w,x),(z,y)) if w is not None else (z,y)
        assert x is not None
        states=[None]*self.N;states[0]=x;Y=[{}for _ in self.parents]
        for v in range(self.N):
            if v:
                p=self.parents[v];key=tuple(states[p][i]for i in K[v])
                states[v]=M[v][key][1]
                Y[v]=Y[p].copy()
            else:Y[v]={h:0 for h in b}
            Y[v].update(zip(a[v],states[v]))
        # State storage includes every retained table and transition witness.
        log['message_cells']=sum(len(z)for z in M if z is not None)
        return w,Y,log
    def evaluate(self,Y,edge_cost=None):
        s=F(1);k=0
        for v in range(self.N):
            for h,u in self.U[v].items():s*=u[Y[v][h]]
            if v:
                a=self.parents[v];z=sum(x!=y for x,y in zip(Y[a],Y[v]))
                q=cost(self.C[v],z)if edge_cost is None else edge_cost(v,Y[a],Y[v])
                k+=q;s*=factor(q)
        return s,k
    def relaxed(self,partition,S,fixed):
        self.validate_partition(partition);self.validate_shares(S)
        for v,m in fixed.items():
            assert 1<=v<self.N and m in modes(self.C[v])
        U=F(1);log=Counter();Y=[[0]*self.H for _ in self.parents]
        for b in partition:
            z,T,L=self._block(b,S,fixed);U*=z;log.update(L)
            for v,r in enumerate(T):
                for h,x in r.items():Y[v][h]=x
        U*=factor(sum(a for a,lam in fixed.values()))
        Y=tuple(map(tuple,Y));T,wire=self.evaluate(Y)
        # Independent exact score of the actual relaxed witness.
        def relaxed_cost(v,a,b):
            if v in fixed:
                x,y=fixed[v];return x+y*sum(u!=w for u,w in zip(a,b))
            return sum(allocated(self.C[v],sum(S[v].get(h,0)for h in B),
                                 sum(a[h]!=b[h]for h in B))for B in partition)
        assert self.evaluate(Y,relaxed_cost)[0]==U
        slack={}
        for v in range(1,self.N):
            if v in fixed:continue
            a=Y[self.parents[v]];b=Y[v]
            s=cost(self.C[v],sum(x!=y for x,y in zip(a,b)))-relaxed_cost(v,a,b)
            assert s>=0
            if s:slack[v]=s
        return U,T,Y,wire,slack,log
    def solve(self,max_cells,max_relaxations,partition=None,shares=None):
        """Certified joint optimum or explicit interval.
        max_cells counts DP table cells; max_relaxations counts block DP batches.
        Neither is a wall/physical memory cap. True full priced MDL, NOT hard wire cap.
        """
        assert isinstance(max_relaxations,int) and max_relaxations>=1
        P=self.partition(max_cells)if partition is None else tuple(map(tuple,partition))
        self.validate_partition(P);assert self.cells(P)<=max_cells
        S=self.default_shares()if shares is None else shares;self.validate_shares(S)
        incumbent=None;ans=None;bits=None;calls=0;queued=[];serial=0;log=Counter()
        def attempt(fixed):
            nonlocal incumbent,ans,bits,calls,serial
            U,T,Y,wire,slack,L=self.relaxed(P,S,fixed);calls+=1;log.update(L)
            if incumbent is None or T>incumbent:
                incumbent=T;ans=Y;bits=wire
            if U>incumbent:
                # If no slack at an unknown node, every assigned affine line
                # overcharges actual cost and the relaxed witness is no worse.
                assert slack
                heappush(queued,(-U,serial,fixed,slack));serial+=1
                log['peak_open']=max(log['peak_open'],len(queued))
        attempt({})
        while queued and -queued[0][0]>incumbent:
            neg,i,fixed,slack=heappop(queued)
            v=max(slack,key=lambda v:(slack[v],-v))
            L=modes(self.C[v])
            if len(self.A[v])<=1:L=L[:1] # singleton's true group is its first line
            if calls+len(L)>max_relaxations:
                heappush(queued,(neg,i,fixed,slack));break
            for m in L:
                f=fixed.copy();f[v]=m;attempt(f)
            log['branched']+=1
        U=max(incumbent,-queued[0][0]) if queued else incumbent
        log.update(relaxations=calls,partition_blocks=len(P),abstract_table_cells=self.cells(P))
        return dict(lower=incumbent,upper=U,certified=(U==incumbent),labels=ans,wire_bits=bits,
                    partition=P,ledger=dict(log))
