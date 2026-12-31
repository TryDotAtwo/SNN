"""Exact generic all-use typed binding table in positive latent raw DAG.

A call environment is any finite observed-union context and local typed
slot tuple. Each possible semantic output label supplies its entire proper
observed complete/censor arc law (None means old fallback). Unknown
argument projection ties output table cells across all calls. Local
Bellman max relaxes these ties, reachable consensus certifies equality.
No row-factor independence assumption; actual whole raw score/replay.
"""
from typed_binding_operation import *
from reusable_memory_kernel import oracle as binary_oracle

def bits(x):
    while x:
        q=x&-x;yield q.bit_length()-1;x-=q
def mask(V):return sum(1<<i for i in set(V))
def first(x):return (x&-x).bit_length()-1

@dataclass(frozen=True)
class Node:
    env:int
    old:tuple # (later index or -1 terminal, relative coefficient)
    native:tuple # one whole arc tuple or None fallback per output label

def payoff(A,V):return sum((p*(1 if j==-1 else V[j])for j,p in A),F(0))

class Chart:
    def __init__(self,N,root,E,K,n):
        self.N=tuple(N);self.root=root;self.n=n
        if not 0<=root<len(N)or type(n)is not int or n<=0:raise ValueError('raw chart root/count')
        for i,X in enumerate(N):
            if not 0<=X.env<E or len(X.native)!=K:raise ValueError('typed chart call ABI')
            for A in (X.old,)+tuple(A for A in X.native if A is not None):
                if any(not (j==-1 or i<j<len(N))or p<0 for j,p in A):raise ValueError('positive forward chart')
        V=[F(0)]*len(N)
        for i in range(len(N)-1,-1,-1):V[i]=payoff(N[i].old,V)
        if V[root]!=1:raise ValueError('old reference law')
    def value(self,P,D,g):
        V=[F(0)]*len(self.N)
        for i in range(len(V)-1,-1,-1):
            X=self.N[i];y=D[P[X.env]];s=payoff(X.old,V);A=X.native[y]
            V[i]=s if A is None else(1-g)*s+g*payoff(A,V)
        return V[self.root]
    def upper(self,P,D,g,meter,trace=True):
        V=[F(0)]*len(self.N);Q=[None]*len(V);I=list(D);W=[Counter()for x in D]
        for i in range(len(V)-1,-1,-1):
            meter.charge('latent_state_updates');X=self.N[i];k=P[X.env];s=payoff(X.old,V);b=None;U=0;chosen=None
            for y in bits(D[k]):
                A=X.native[y];x=s if A is None else(1-g)*s+g*payoff(A,V)
                if b is None or x>b:b=x;U=1<<y;chosen=y
                elif x==b:U|=1<<y
            V[i]=b;Q[i]=U,chosen
        if trace:
            # For a fixed maximizing local action, every tied output
            # with equal payoff need NOT have the same successor support.
            # Restrict to same entire arc effect, then reachable policy
            # consensus is exact, not a false tie-policy certificate.
            seen={self.root};T=[self.root]
            while T:
                i=T.pop();X=self.N[i];k=P[X.env];U,y=Q[i];A=X.native[y]
                q=mask(z for z in bits(U)if X.native[z]==A);I[k]&=q;W[k][q]+=self.n
                R=X.old if A is None else X.old+A
                for j,p in R:
                    if j>=0 and p and j not in seen:seen.add(j);T.append(j)
        return V[self.root],tuple(I),tuple(tuple(q.items())for q in W)

def powered(V,cap):
    z=F(1)
    for p,n in V:
        if cap is not None and z.numerator.bit_length()+z.denominator.bit_length()+n*(p.numerator.bit_length()+p.denominator.bit_length())>cap:raise Refuse('latent exact product operands')
        z*=p**n
    return z

class LatentLedger:
    def __init__(self,S,E,charts,gate,oracle,replay=None,bit_cap=None):
        self.S=S;self.E=tuple(S.env(e)for e in E);self.C=tuple(charts);self.gate=gate;self.g=F(gate[1],sum(gate));self.oracle=F(oracle);self.U=universal_partition(S,self.E);self.replay=replay;self.bit_cap=bit_cap
        if len(set(self.E))!=len(self.E)or not self.C or min(gate)<1 or gcd(*gate)!=1 or self.oracle<1:raise ValueError('latent typed ledger')
    def upper(self,P,D,meter,trace=True):
        I=list(D);W=[Counter()for x in D];Q=[]
        for C in self.C:
            u,a,b=C.upper(P,D,self.g,meter,trace);Q.append((u,C.n))
            if trace:
                for j,x in enumerate(a):I[j]&=x;W[j].update(dict(b[j]))
        return powered(Q,self.bit_cap),tuple(I),tuple(tuple(q.items())for q in W)
    def raw(self,M):
        D=tuple(M.output(e)for e in self.E);P=tuple(range(len(D)))
        return powered(((C.value(P,D,self.g),C.n)for C in self.C),self.bit_cap)
    def decoded_replay(self,M,q):
        Y=Model.read(M.wire(),M.base)
        if self.raw(Y)!=q or self.replay is not None and self.replay(Y)!=q:raise AssertionError('decoded latent typed raw score')
        return Y

def renewal_ledger(S,docs,base,extract,gate,bit_cap=None):
    """Concrete markerless variable-length native word emitter; every
    boundary old or native latent, input slots at causal observed prefix.
    Proper independent causal pending observer for strict replay."""
    D=tuple(docs);E=tuple(sorted({S.env(extract(w[:i]))for w,n in D for i in range(len(w))}));I={e:i for i,e in enumerate(E)};C=[];P=[]
    for w,n in D:
        Q=[F(1)]
        for i,y in enumerate(w):
            p=F(base(w[:i],y))
            if p<=0:raise ValueError('positive raw base')
            Q.append(Q[-1]*p)
        N=len(w);A=[]
        for i in range(N):
            V=[]
            for u in S.outputs:
                if u is None:V.append(None);continue
                k=min(len(u),N-i);V.append(((-1 if i+k==N else i+k,Q[i]/Q[i+k]),)if w[i:i+k]==u[:k]else ())
            A.append(Node(I[S.env(extract(w[:i]))],((-1 if i+1==N else i+1,F(1)),),tuple(V)))
        if A:C.append(Chart(A,0,len(E),len(S.outputs),n));P.append((w,n,Q[-1]))
    O,_=binary_oracle(D,base,bit_cap) # concrete binary check; generic caller may supply own proper oracle
    def replay(M):
        g=F(gate[1],sum(gate));Z=[]
        for w,n,p in P:
            B={b'':F(1)}
            for i,y in enumerate(w):
                T=defaultdict(F);h=w[:i]
                for u,q in B.items():
                    if u:
                        if u[0]==y:T[u[1:]]+=q
                    else:
                        x=M.call(extract(h));a=g if x is not None else F(0);T[b'']+=q*(1-a)*F(base(h,y))
                        if x is not None and x[0]==y:T[x[1:]]+=q*a
                B={u:q for u,q in T.items()if q}
            Z.append((sum(B.values())/p,n))
        return powered(Z,bit_cap)
    return LatentLedger(S,E,C,gate,O,replay,bit_cap)

def table_search(base,L,C,P,meter,best=F(1),BM=None,byte_cap=None):
    """Exact fixed projection raw nonlinear latent table search.
    Whole table defaults separately; mandatory exception code lower.
    """
    st=perf_counter();S=Counter();G=groups(P);K=tuple(tuple(c.at(L.E[I[0]])for c in C)for I in G);cost=tuple(sum(map(ul,k))+L.S.width for k in K);reason=None;allmask=(1<<len(L.S.outputs))-1
    def cap():return min(strict_fee_cap(L.oracle,best),byte_cap)if byte_cap is not None else strict_fee_cap(L.oracle,best)
    try:
      for d in range(len(L.S.outputs)):
        fee0=len(Model(base,L.S,C,d,(),L.gate).wire())-len(base);stack=[(tuple(allmask for x in G),None)];seen=set()
        def fee(D):
            J=[i for i,x in enumerate(D)if not x&(1<<d)]
            return fee0+sum(cost[i]for i in J)+ul(len(J))-ul(0)
        while stack:
            meter.charge('table_boxes');D,U0=stack.pop();S['boxes']+=1;f=fee(D)
            if f>cap()or U0 is not None and U0<=best*F(1<<(8*f)):S['fee_prunes']+=1;continue
            raw,I,W=L.upper(P,D,meter);S['bellman_bounds']+=1;U=min(raw,L.oracle)
            if U<=best*F(1<<(8*f)):S['bellman_prunes']+=1;continue
            if all(I):
                R=tuple(d if x&(1<<d)else first(x)for x in I)
                if R not in seen:
                    seen.add(R);X=Model(base,L.S,C,d,tuple((k,y)for k,y in sorted(zip(K,R))if y!=d),L.gate);q=raw/F(1<<(8*(len(X.wire())-len(base))))
                    if raw>L.oracle:raise AssertionError('proper consensus oracle')
                    if q>best and (byte_cap is None or len(X.wire())-len(base)<=byte_cap):
                        BM=L.decoded_replay(X,raw);best=q;S['accepted']+=1
                if U<=best*F(1<<(8*f)):S['consensus_prunes']+=1;continue
            if all(x.bit_count()==1 for x in D):
                if not all(I):raise AssertionError('singleton tied raw')
                continue
            O=[]
            for j,x in enumerate(D):
                n=x.bit_count()
                if n<=1:continue
                for q,v in W[j]:
                    a=(q&x).bit_count()
                    if 0<a<n:O.append((F(min(a,n-a),n),v,-j,q&x))
            if O:_,_,j,q=max(O);j=-j
            else:
                j=max(range(len(D)),key=lambda j:D[j].bit_count());x=D[j];q=mask(tuple(bits(x))[:x.bit_count()//2])
            A=list(D);B=list(D);A[j]=q;B[j]^=q
            if not A[j]or not B[j]:raise AssertionError('strict label domain split')
            meter.retain(len(stack)+len(seen)+2);stack.extend(((tuple(A),U),(tuple(B),U)))
    except Refuse as e:reason=str(e)
    return BM,best,dict(S,complete=reason is None,reason=reason,upper=best if reason is None else L.oracle,seconds=perf_counter()-st)

def projection_search_latent(base,L,V,meter,*,byte_cap=None,complete_columns=True):
    """Unknown formal arity/typed binding, exact whole latent table.
    No pointwise maximal-profile dominance (not valid with latent paths).
    Same partition + no greater actual binding/key costs safe generally."""
    st=perf_counter();best=F(1);BM=None;S=Counter();seen={};reason=None;N=len(L.E)
    def cap():return min(strict_fee_cap(L.oracle,best),byte_cap)if byte_cap is not None else strict_fee_cap(L.oracle,best)
    def visit(J,last,P,keylen,bind):
        nonlocal BM,best
        meter.charge('projection_nodes');S['nodes']+=1;C=tuple(sorted(V[j][0]for j in J));f=len(Model(base,L.S,C,0,(),L.gate).wire())-len(base)
        if f>cap():S['fee_prunes']+=1;return
        T=seen.setdefault(P,[])
        for i,a,b,K in T:
            if i<=last and a<=len(J)and b<=bind and all(x<=y for x,y in zip(K,keylen)):S['partition_dominance']+=1;return
        T[:]=[(i,a,b,K)for i,a,b,K in T if not(last<=i and len(J)<=a and bind<=b and all(x<=y for x,y in zip(keylen,K)))]
        T.append((last,len(J),bind,keylen));meter.retain(sum(map(len,seen.values())))
        BM,best,R=table_search(base,L,C,P,meter,best,BM,byte_cap)
        for k,v in R.items():
            if type(v)is int:S['table_'+k]+=v
        if not R['complete']:raise Refuse(R['reason'])
        for j in range(last+1,len(V)):
            meter.charge('column_checks');c,Q=V[j];R=refine(P,Q)
            if R==P:S['redundant_columns']+=1;continue
            visit(J+(j,),j,R,tuple(a+ul(v)for a,v in zip(keylen,Q)),bind+len(c.wire()))
    try:visit((),-1,(0,)*N,(0,)*N,0)
    except (Refuse,RecursionError)as e:reason=str(e)or'recursion refusal'
    complete=reason is None and complete_columns
    return BM,best,dict(S,complete=complete,reason=reason if reason is not None else None if complete_columns else'partial column generation',upper=best if complete else L.oracle,seconds=perf_counter()-st,partitions=len(seen))
