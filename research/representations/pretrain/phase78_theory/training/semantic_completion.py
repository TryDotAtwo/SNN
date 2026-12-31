"""Semantics-first exact completion search for a shared pure library.

Reachable full semantic signatures under remaining record budget are
relaxed by critical-path cost (max child, NOT tree sum). Actual shared
DAG cost is recovered by backward demanded-signature producer search
with cycle checks. Payoff scored on whole observed raw law first; lower
cost + raw order excludes semantic roots before syntax realization.
Finite cap refusal explicit; no hidden supplied task/output labels.
"""
from reusable_memory_kernel import *
from semantic_library_synthesis import strict_fee_cap,Prefix
from partial_library_upper import Meter
from heapq import heappush,heappop
from time import perf_counter

def local_record(A,I,w):
    # Abstract signature IDs can exceed local pointer capacity. Remap
    # the distinct operands to actual small local numbers solely to
    # compute physical tariff; semantics evaluated in full signature bank.
    K=sorted(set(I.refs));J={i:j for j,i in enumerate(K)}
    if len(K)>1<<(8*w):return None
    X=Ins(I.tag,I.arg,tuple(J[i]for i in I.refs));return len(A.record(X,w))

def critical_offers(A,V,d,w,B):
    """Complete MEM1 opcode offers, filtering operands by actual
    critical-path fee BEFORE Cartesian expansion."""
    yield from A.offers((),w,B)
    def elig(t,c):return tuple(i for i,x in enumerate(V)if x[0]==t and d[i]+c<=B)
    c=1+w
    for i in elig(BIT,c):yield Ins(5,0,(i,))
    c=1+2*w;Q=elig(BIT,c)
    for i in Q:
        for j in Q:
            if i<=j:yield Ins(4,0,(i,j))
    c=1+3*w
    for R in product(elig(BIT,c),elig(WORD,c),elig(WORD,c)):yield Ins(7,0,R)
    for k in range(2,min(A.W,(B-2)//w)+1):
        c=1+len(put(k))+k*w
        for R in product(elig(WORD,c),repeat=k):yield Ins(6,0,R)

class Closure:
    def __init__(self,A,V,budget,w,meter):
        self.A=A;self.w=w;self.budget=budget;self.meter=meter;self.V=list(V);self.I={x:i for i,x in enumerate(V)}
        if len(self.I)!=len(V):raise ValueError('unique partial semantic values')
        self.seed=len(V);self.d=[0]*len(V);self.P=[{}for x in V];self.eval={};self.birth=[];self.must=[];self.nprod=0;self.nmust=0;self.rounds=0
        self.compute()
    def retain(self):self.meter.retained(len(self.V)+len(self.eval)+self.nprod+self.nmust)
    def compute(self):
        A=self.A;B=self.budget;w=self.w;changed=True
        while changed:
            changed=False;self.rounds+=1;V=tuple(self.V);T=tuple(x[0]for x in V)
            for I in critical_offers(A,V,self.d,w,B):
                self.meter.charge('closure_offers');c=local_record(A,I,w)
                if c is None:continue
                d=c+max((self.d[i]for i in I.refs),default=0)
                if d>B:continue
                if I not in self.eval:
                    self.eval[I]=A.evaluate(I,V);self.meter.charge('closure_signature_evals');self.retain()
                x=self.eval[I];j=self.I.get(x)
                if j is None:
                    j=len(self.V);self.I[x]=j;self.V.append(x);self.d.append(d);self.P.append({});changed=True;self.retain()
                elif d<self.d[j]:self.d[j]=d;changed=True
                if j<self.seed or j in I.refs:continue
                # Same resulting function and same predecessor SET:
                # sharing/availability future identical, cheapest actual
                # record sufficient, repeated refs preserved in I.
                K=frozenset(I.refs);old=self.P[j].get(K)
                if old is None or c<old[0]:
                    self.P[j][K]=c,I
                    if old is None:self.nprod+=1;self.retain()
        self.birth=[0 if i<self.seed else min(c for c,I in Q.values())for i,Q in enumerate(self.P)]
        # Monotone must-dependency underapprox, all finite derivations.
        # Cyclic producer alternatives may weaken it but cannot create
        # a false mandatory ancestor. Every actual simple live DAG
        # producer appears in P within this relaxed critical path bound.
        self.must=[frozenset()if i<self.seed else frozenset((i,))for i in range(len(self.V))]
        self.nmust=sum(map(len,self.must));self.retain()
        changed=True
        while changed:
            changed=False
            for i in range(self.seed,len(self.V)):
                U=None
                for K in self.P[i]:
                    self.meter.charge('must_producers');Q=frozenset().union(*(self.must[j]for j in K))
                    U=Q if U is None else U&Q
                D=self.must[i]|U
                if D!=self.must[i]:self.nmust+=len(D)-len(self.must[i]);self.must[i]=D;self.retain();changed=True
    def root_lower(self,R):
        Q=frozenset().union(*(self.must[j]for j in R))
        return max(max(self.d[j]for j in R),sum(self.birth[j]for j in Q)),Q
    def stats(self):
        return dict(signatures=len(self.V),productions=self.nprod,rounds=self.rounds,unique_evals=len(self.eval),must_records=sum(map(len,self.must)))

def observed_profile(A,R):
    """Whole observed relative transition tape identical iff same
    available/mismatch/censor/complete destination tuple at every
    observed union state. Only score cache: code realization remains
    separate for different semantic root tuples."""
    V=R[0][1];U=tuple(v[1]for v in R[1:]);Q=[]
    for w,n,P in A.prep:
        for i in range(len(w)):
            for m in range(A.M):
                e=A.index[w[:i],m];u=V[e]
                if u is None:Q.append((-1,));continue
                k=min(len(u),len(w)-i)
                if w[i:i+k]!=u[:k]:Q.append((0,));continue
                if i+k==len(w):Q.append((1,));continue # terminal complete/strict same
                nxt=sum(v[e]<<j for j,v in enumerate(U));Q.append((2,k,nxt))
    return tuple(Q)

def realize(C,P,R,gate,max_record,*,meter,base_fee_cap=None):
    """Minimum actual code realizing specified root signatures in
    partial library, within admitted remaining record budget. Branch
    backward on producer of required signature; acyclic graph, exact
    shared deps, all actual decoded bytes and optional paid ceiling.
    """
    A=C.A;known=set(range(C.seed));target=set(R)-known;best=None;fee=None;stats=Counter();reason=None
    base_ins=P.instructions;seed=len(base_ins)
    if seed!=C.seed:raise ValueError('partial producer seed order')
    required=frozenset().union(*(C.must[j]for j in R))
    def cyclic(D):
        ready=set();gray=set()
        def dfs(j):
            if j in gray:return True
            if j in ready or j not in D:return False
            gray.add(j)
            if any(dfs(k)for k in D[j][1].refs):return True
            gray.remove(j);ready.add(j);return False
        return any(dfs(j)for j in D)
    def finish(D):
        nonlocal best,fee
        I=list(base_ins);idx={j:j for j in known};Q=set(D)
        while Q:
            J=[j for j in Q if all(k in idx for k in D[j][1].refs)]
            if not J:raise AssertionError('acyclic producer order')
            for j in sorted(J):
                x=D[j][1];idx[j]=len(I);I.append(Ins(x.tag,x.arg,tuple(idx[k]for k in x.refs)));Q.remove(j)
        X=A.program(tuple(I),tuple(idx[j]for j in R),gate)
        if not seed and ptrwidth(len(X.instructions))!=C.w:return
        z=X.wire();f=len(z)-len(A.base_cp)
        stats['decoded_realizations']+=1
        if base_fee_cap is not None and f>base_fee_cap:return
        if fee is None or f<fee:fee=f;best=X
    stack=[({},target,0)];ret=1+len(target)
    try:
        while stack:
            D,N,c=stack.pop();ret-=1+len(D)+len(N);meter.charge('producer_nodes');stats['nodes']+=1
            Q=(N|required|frozenset().union(*(C.must[j]for j in N)))-known-set(D)
            # Mandatory closure from target & demanded children; sum
            # min distinct missing instruction fee once, shared aliases.
            low=c+sum(C.birth[j]for j in Q)
            if low>max_record or len(D)+len(Q)+seed>1<<(8*C.w):stats['fee_prunes']+=1;continue
            if not seed and fee is not None and A.lower_fee(len(D)+len(Q),low,C.w)>=fee:stats['incumbent_fee_prunes']+=1;continue
            if cyclic(D):stats['cycle_prunes']+=1;continue
            pending=N-known-set(D)
            if not pending:
                finish(D);continue
            j=min(pending,key=lambda j:(len(C.P[j]),-len(C.must[j]),j))
            E=sorted(C.P[j].values(),key=lambda x:(x[0]+sum(C.birth[k]for k in set(x[1].refs)-known-set(D)),len(x[1].refs)))
            for p,I in reversed(E):
                if c+p>max_record:continue
                X=dict(D);X[j]=p,I;Y=N|set(I.refs);ret+=1+len(X)+len(Y);meter.retained(ret);stack.append((X,Y,c+p))
    except (Refuse,RecursionError)as e:reason=str(e)or'recursion refusal'
    return best,dict(stats,complete=reason is None,reason=reason,bytes=fee)

def semantics_first(architectures,base,oracle,*,byte_cap=None,work_cap=None,record_cap=None,score_cap=None,deadline=float('inf'),incumbent=None):
    """Global complete semantics-first finite search or explicit upper.
    All architectures/physical width tiers. Score possible complete
    root signatures even when joint code not feasible; admissible raw
    paid upper ranks them, then targeted actual shared DAG realization.
    """
    st=perf_counter();M=Meter(work_cap,record_cap,deadline);best=F(1);BM=None;S=Counter();pending=F(1);reason=None;details=[]
    if incumbent is not None:
        X,q=incumbent
        A=next((A for A in architectures if A.s==X.memory_bits and A.W==X.word_cap and X.gate in A.gates and X.base==base),None)
        f=len(X.wire())-len(base)
        if A is None or byte_cap is not None and f>byte_cap or A.replay(X)/F(1<<(8*f))!=q or q<1:raise ValueError('verified incumbent same declared scope')
        BM,best=X,q
    def cap():return min(strict_fee_cap(oracle,best),byte_cap)if byte_cap is not None else strict_fee_cap(oracle,best)
    try:
        for A in sorted(architectures,key=lambda X:X.lower_fee(0,0,1)):
            N=max(0,cap())
            for w in range(1,ptrwidth(N)+1):
                if w>1 and N<=1<<(8*(w-1)):continue
                fee=A.lower_fee(0,0,w);B=cap()-fee
                if B<0:continue
                C=Closure(A,(),B,w,M);S['closures']+=1;R0=[]
                D=[tuple(i for i,x in enumerate(C.V)if x[0]==t)for t in A.output_types];cache={}
                for R in product(*D):
                    M.charge('root_tuples');lo,Q=C.root_lower(R)
                    if lo>B or len(Q)>1<<(8*w):S['root_fee_prunes']+=1;continue
                    V=tuple(C.V[i]for i in R);key=observed_profile(A,V);S["profile_cells"]+=len(key)
                    for gate in A.gates:
                        k=gate,key
                        if k not in cache:
                            if score_cap is not None and S['raw_scores']>=score_cap:raise Refuse('completion raw score cap')
                            raw=A.raw(V,gate);cache[k]=raw;S['raw_scores']+=1
                        else:raw=cache[k];S['raw_profile_hits']+=1
                        if not 0<=raw<=oracle:raise AssertionError('proper completion oracle')
                        u=raw/F(1<<(8*(fee+lo)))
                        if u>best:
                            M.retained(len(R0)+len(cache)+len(C.V)+len(C.eval)+C.nprod+C.nmust+1);R0.append((u,R,gate,raw))
                        else:S['root_paid_prunes']+=1
                R0.sort(reverse=True,key=lambda x:x[0]);S['root_candidates']+=len(R0)
                for u,R,g,raw in R0:
                    if u<=best:S['ordered_root_prunes']+=1;break
                    b=strict_fee_cap(raw,best);b=min(b,byte_cap)if byte_cap is not None else b;lim=min(B,b-fee)
                    if lim<0:continue
                    X,T=realize(C,Prefix((),(),0),R,g,lim,meter=M,base_fee_cap=b)
                    S['realization_calls']+=1;S['realization_nodes']+=T.get('nodes',0)
                    if X is not None:
                        q=raw/F(1<<(8*(len(X.wire())-len(base))))
                        if q>best:
                            if A.replay(X)!=raw:raise AssertionError('semantic-first causal replay')
                            BM=X;best=q;S['accepted']+=1
                    if not T['complete']:raise Refuse('targeted realization refused: '+str(T['reason']))
                details.append(dict(memory_bits=A.s,word_cap=A.W,width=w,cap=B,**C.stats()))
    except Refuse as e:reason=str(e)
    return BM,best,dict(S|M.S,complete=reason is None,reason=reason,upper=best if reason is None else oracle,details=details,seconds=perf_counter()-st,retained_named=M.peak,evaluated_signature_cells=sum(A.evaluated_cells for A in architectures),raw_state_points=sum(A.raw_state_points for A in architectures))
