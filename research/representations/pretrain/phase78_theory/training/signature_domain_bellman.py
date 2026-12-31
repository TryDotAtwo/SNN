"""Exact branch-and-bound over tied semantic root-signature domains.

Closure gives a finite overapprox of root semantics under actual code.
Local positive Bellman dominance relaxes shared root choices across
observed uses, never splits a whole native law into independent arcs.
Actual code lower: critical paths, mandatory ancestor intersection, and
disjoint missing root creator costs. Singleton or consistent local
witness -> targeted exact shared DAG realization and causal replay.

Pointwise/no pending/one observable boundary state is automatically
specialized to exact empirical-row factor maxima (not a latent DP).
No data access in this module; caller supplies existing Architecture.
"""
from semantic_completion import *
from collections import Counter,defaultdict
from heapq import heappush,heappop

def bits(x):
    while x:
        y=x&-x;yield y.bit_length()-1;x-=y

def mask(V):
    x=0
    for i in V:x|=1<<i
    return x

def first(x):return (x&-x).bit_length()-1

class Fee:
    def __init__(self,C,meter):
        self.C=C;self.meter=meter;self.must=tuple(mask(q)for q in C.must);self.ind=tuple(max(d,sum(C.birth[j]for j in q))for d,q in zip(C.d,C.must));self.seed=(1<<C.seed)-1;self.cache={}
    def info(self,D):
        if D in self.cache:return self.cache[D]
        lo=None;Q=None;birth=None
        for i in bits(D):
            d=self.ind[i];lo=d if lo is None else min(lo,d);v=self.C.birth[i];birth=v if birth is None else min(birth,v);Q=self.must[i]if Q is None else Q&self.must[i]
        if lo is None:raise ValueError('empty signature domain')
        out=lo,Q,birth;self.meter.retained(len(self.cache)+1);self.cache[D]=out;return out
    def lower(self,D):
        Z=[self.info(x)for x in D];Q=0
        for _,q,_ in Z:Q|=q
        k=sum(self.C.birth[i]for i in bits(Q));n=Q.bit_count();taken=0
        # Roots that cannot use a seed or a mandatory paid signature
        # must create some new signature. Choose disjoint domains,
        # count each needed record at most once. Greedy clique is a
        # safe lower bound, not a claim of strongest combinatorial fee.
        for x,z in sorted(zip(D,Z),key=lambda a:a[1][2],reverse=True):
            if x&(Q|self.seed)or x&taken:continue
            k+=z[2];n+=1;taken|=x
        return max(k,max(z[0]for z in Z)),n

@dataclass
class Bound:
    raw:F
    witness:tuple # intersection of locally maximizing masks, 0 conflict
    votes:tuple # per root ((mask,weight),...) exact reach support
    profile:object=None

class Tape:
    """Compile local output effect bitsets for all observed union states.
    A latent Bellman row uses only current domain membership of these
    masks. Source signs are full semantic values, not hidden labels.
    """
    def __init__(self,C,domains,meter,gate):
        self.C=C;self.A=C.A;self.g=F(gate[1],sum(gate));self.gate=gate;self.meter=meter;self.S=Counter();self.factors=[];self.B=[];self.E=[];self.prep=[];self.point=False;self.t0=perf_counter()
        A=self.A;R=domains;records=0
        # If every admitted emission is unavailable or one symbol and
        # hidden carrier has one state, raw predictive rows have exactly
        # known boundary/memory. Pointwise relaxation is then stronger
        # than per-document local Bellman max (ties all same histories).
        self.point=A.M==1 and all(all(v is None or len(v)==1 for v in C.V[j][1])for j in bits(R[0]))
        self.emits=tuple(bits(R[0]))
        if self.point:
            counts=defaultdict(Counter)
            for doc,n in A.docs:
                for i,y in enumerate(doc):counts[doc[:i]][y]+=n
            for h,V in counts.items():
                e=A.index[h,0];G=defaultdict(int)
                for j in self.emits:
                    meter.charge('effect_compile');u=C.V[j][1][e];G[u]|=1<<j
                row=[]
                for u,D in G.items():
                    p=F(1)
                    for y,n in V.items():
                        b=F(A.base(h,y));q=b if u is None else (1-self.g)*b+self.g*int(u[0]==y)
                        p*= (q/b)**n
                    row.append((p,D))
                records+=len(row);meter.retained(records);self.factors.append(tuple(sorted(row,reverse=True,key=lambda x:x[0])))
            meter.retained(sum(map(len,self.factors)))
        else:
            Bmask=0
            for x in R[1:]:Bmask|=x
            Bsign=tuple(bits(Bmask))
            # Shared bit signatures grouped by local environment.
            for e in range(len(A.E)):
                Q=[0,0]
                for j in Bsign:meter.charge('bit_compile');Q[C.V[j][1][e]]|=1<<j
                records+=1;meter.retained(records);self.B.append(tuple(Q))
            for w,n,P in A.prep:
                row=[]
                for i in range(len(w)):
                    for m in range(A.M):
                        e=A.index[w[:i],m];G=defaultdict(int)
                        for j in self.emits:
                            meter.charge('effect_compile');u=C.V[j][1][e]
                            if u is None:k=-1
                            else:
                                k=min(len(u),len(w)-i)
                                if w[i:i+k]!=u[:k]:k=0
                            G[k]|=1<<j
                        H=tuple((k,Q,self.g*P[i]/P[i+k]if k>0 else F(0))for k,Q in G.items())
                        records+=len(H)+1;meter.retained(records);row.append((e,H))
                self.prep.append((w,n,P,tuple(row)))
            meter.retained(sum(len(r)for w,n,P,r in self.prep)+sum(len(G)for w,n,P,r in self.prep for e,G in r)+len(self.B))
        self.prep_seconds=perf_counter()-self.t0
    def _point(self,D):
        z=F(1);I=D[0];V=Counter();self.S['point_bounds']+=1
        for row in self.factors:
            self.S['point_row_updates']+=1;self.meter.charge('point_row_updates')
            p,S=next((p,Q&D[0])for p,Q in row if Q&D[0])
            # Equal local values may arise from different emissions.
            # Include every tied max factor (consensus set).
            Q=0
            for q,t in row:
                if q==p:Q|=t&D[0]
                elif q<p:break
            z*=p;I&=Q;V[Q]+=1
        return Bound(z,(I,),(tuple(V.items()),))
    def _latent(self,D):
        A=self.A;g=self.g;I=list(D);V=[Counter()for x in D];products=[];nextmap={};self.S['bellman_bounds']+=1
        for w,n,P,row in self.prep:
            N=len(w);F0=[[F(1)]*A.M for _ in range(N+1)];policy=[None]*(N*A.M)
            for i in range(N-1,-1,-1):
                for m in range(A.M):
                    self.meter.charge('bellman_state_updates');self.S['bellman_state_updates']+=1
                    e,G=row[i*A.M+m];old=F0[i+1][m];base=(1-g)*old;best=None;T=None
                    # Feasible next states are independent bit choices
                    # from their whole signature domains, local only.
                    S=nextmap.get(e)
                    if S is None:
                        S=(0,)
                        for k,X in enumerate(D[1:]):
                            U=tuple(v for v in (0,1)if self.B[e][v]&X)
                            S=tuple(a|(v<<k)for a in S for v in U)
                        if not S:raise AssertionError('nonempty next state domain')
                        nextmap[e]=S
                    for k,Q,r in G:
                        Q&=D[0]
                        if not Q:continue
                        self.S['local_effects']+=1
                        if k==-1:value=old;j=-1
                        elif k==0:value=base;j=-1
                        else:
                            if i+k==N:x=F(1);j=-1
                            else:j=max(S,key=lambda j:F0[i+k][j]);x=F0[i+k][j]
                            value=base+r*x
                        if best is None or value>best:
                            best=value;T=k,j,Q
                    if best is None:raise AssertionError('nonempty emission root')
                    F0[i][m]=best;policy[i*A.M+m]=T
            products.append((F0[0][0],n))
            # Only positive paths under this maximizing local policy
            # require consistent choices. Old edges always positive;
            # available-mismatch native has no observed transition.
            reach={(0,0)}
            for i in range(N):
                for m in range(A.M):
                    if (i,m)not in reach:continue
                    k,j,Q=policy[i*A.M+m];I[0]&=Q;V[0][Q]+=n
                    if i+1<N:reach.add((i+1,m))
                    if k>0 and i+k<N:
                        reach.add((i+k,j));e,_=row[i*A.M+m]
                        for t,X in enumerate(D[1:],1):
                            Q=self.B[e][(j>>(t-1))&1]&X;I[t]&=Q;V[t][Q]+=n
        return Bound(checked_product(products,A.bit_cap),tuple(I),tuple(tuple(x.items())for x in V))
    def evaluate(self,D):
        # Partition tree visits each domain once; refined heap records
        # carry their actual bound, so no duplicate global memo needed.
        return self._point(D)if self.point else self._latent(D)

def pick(C,D,F0):
    return min(bits(D),key=lambda i:(F0.ind[i],C.birth[i],i))

def split_box(C,D,B,F0):
    """Deterministic safe split on actual local choice disagreement.
    Minimize largest remaining Cartesian fraction (balanced subset),
    then favor actual repeated witness use; no probabilistic claim.
    Fall back to structural fee rank median for semantically flat box.
    """
    choices=[]
    for j,X in enumerate(D):
        n=X.bit_count()
        if n<=1:continue
        for Q,m in B.votes[j]:
            Q&=X;z=Q.bit_count()
            if 0<z<n:
                # Ratio exact, compare F; tie useful actual weighted
                # number of observed reachable maximizing uses.
                choices.append((F(min(z,n-z),n),m,-j,Q))
    if choices:
        _,_,j,Q=max(choices);j=-j
    else:
        j=max(range(len(D)),key=lambda j:D[j].bit_count());X=D[j];T=sorted(bits(X),key=lambda i:(F0.ind[i],i));Q=mask(T[:len(T)//2])
    if not Q or Q==D[j]:raise AssertionError('strict box partition')
    A=list(D);Z=list(D);A[j]=Q;Z[j]=D[j]^Q
    return tuple(A),tuple(Z)

def box_search(C,oracle,gate,fee0,best,BM,*,byte_cap=None,meter,score_cap=None,frontier_cap=None):
    """Complete within one architecture/physical pointer tier and gate.
    Basic closure root domains over all generated typed signatures.
    Pending upper survives resource refusal. Actual raw consensus
    witness has equality to local relaxed value, not just proposal.
    """
    A=C.A;F0=Fee(C,meter);B=C.budget;D=tuple(mask(i for i,x in enumerate(C.V)if x[0]==t and F0.ind[i]<=B)for t in A.output_types);S=Counter();tested=set();T=None;Q=[];serial=0;reason=None;active_upper=None;prep=0.;heap_records=0
    if not all(D):return BM,best,dict(complete=True,upper=best,reason=None)
    def cap():return min(strict_fee_cap(oracle,best),byte_cap)if byte_cap is not None else strict_fee_cap(oracle,best)
    def add(d):
        nonlocal serial,heap_records
        lo,n=F0.lower(d);fee=fee0+lo
        if fee>cap()or n>1<<(8*C.w):S['fee_prunes']+=1;return
        # Safe cheap global oracle price bound before actual chart.
        upper=oracle/F(1<<(8*fee))
        if upper<=best:S['oracle_prunes']+=1;return
        if frontier_cap is not None and len(Q)>=frontier_cap:raise Refuse('signature-domain frontier cap')
        heap_records+=1+len(d);meter.retained(heap_records+len(tested));serial+=1;heappush(Q,(-upper,serial,d,lo,None))
    def accept(d,roots,raw,lo):
        nonlocal BM,best
        if roots in tested:return
        meter.retained(heap_records+len(tested)+1);tested.add(roots)
        b=strict_fee_cap(raw,best);b=min(b,byte_cap)if byte_cap is not None else b;lim=min(B,b-fee0)
        if lim<0:return
        # Full tuple structural bound (no relaxed domain alias fee).
        l,r=C.root_lower(roots)
        if l>lim:S['witness_fee_prunes']+=1;return
        X,V=realize(C,Prefix((),(),0),roots,gate,lim,meter=meter,base_fee_cap=b);S['realization_calls']+=1;S['realization_nodes']+=V.get('nodes',0)
        if X is not None:
            q=raw/F(1<<(8*(len(X.wire())-len(A.base_cp))))
            if q>best:
                if A.replay(X)!=raw:raise AssertionError('root-domain independent causal replay')
                BM=X;best=q;S['accepted']+=1
        if not V['complete']:raise Refuse('signature-domain producer refusal')
    try:
        add(D)
        if Q:T=Tape(C,D,meter,gate);prep=T.prep_seconds
        while Q:
            neg,_,d,lo,R=heappop(Q);heap_records-=1+len(d)+(sum(map(len,R.votes))if R is not None else 0);active_upper=-neg;meter.charge('box_pops');S['pops']+=1
            if active_upper<=best:active_upper=None;break
            fee=fee0+lo
            if fee>cap():S['fee_prunes']+=1;active_upper=None;continue
            if R is None:
                if score_cap is not None and S['box_bounds']>=score_cap:raise Refuse('signature-domain bound cap')
                R=T.evaluate(d);S['box_bounds']+=1
                upper=min(oracle,R.raw)/F(1<<(8*fee))
                if upper<=best:S['bellman_prunes']+=1;active_upper=None;continue
                # Actual bounded priority; refine then reinsert if some
                # competing cheap node has larger admissible upper.
                if Q and upper< -Q[0][0]:
                    heap_records+=1+len(d)+sum(map(len,R.votes));meter.retained(heap_records+len(tested));serial+=1;heappush(Q,(-upper,serial,d,lo,R));active_upper=None;continue
                active_upper=upper
            # If witness intersections across all active local uses
            # nonempty, every chosen tuple attains raw Bellman value.
            if all(R.witness):
                roots=tuple(pick(C,x,F0)for x in R.witness)
                if R.raw>oracle:raise AssertionError('consensus proper raw oracle')
                S['consensus']+=1;accept(d,roots,R.raw,lo)
                if active_upper<=best:S['consensus_prunes']+=1;active_upper=None;continue
            if all(x.bit_count()==1 for x in d):
                # Singleton proper exact upper, even if gate fallback
                # leaves a hidden update root unobserved on FIT.
                roots=tuple(first(x)for x in d)
                if not all(R.witness):raise AssertionError('singleton local consistency')
                accept(d,roots,R.raw,lo);active_upper=None;continue
            for x in split_box(C,d,R,F0):add(x)
            active_upper=None
    except Refuse as e:reason=str(e)
    upper=best
    if reason:
        upper=max([best]+([-Q[0][0]]if Q else[])+([active_upper]if active_upper is not None else[]))
        # If refusal during initial comp/prep or child enqueue, the
        # current branch's crude oracle lower-price upper remains safe.
        upper=max(upper,oracle/F(1<<(8*fee0)))
    return BM,best,dict(S,complete=reason is None,upper=upper,reason=reason,pointwise=None if T is None else T.point,prep_seconds=prep,**({}if T is None else dict(T.S)))

def domain_search(architectures,base,oracle,*,byte_cap=None,work_cap=None,record_cap=None,score_cap=None,frontier_cap=None,deadline=float('inf')):
    st=perf_counter();M=Meter(work_cap,record_cap,deadline);best=F(1);BM=None;details=[];S=Counter();reason=None
    def cap():return min(strict_fee_cap(oracle,best),byte_cap)if byte_cap is not None else strict_fee_cap(oracle,best)
    try:
        for A in sorted(architectures,key=lambda a:a.lower_fee(0,0,1)):
            N=max(0,cap())
            for w in range(1,ptrwidth(N)+1):
                if w>1 and N<=1<<(8*(w-1)):continue
                fee=A.lower_fee(0,0,w);B=cap()-fee
                if B<0:continue
                C=Closure(A,(),B,w,M)
                gmin=min(sum(len(put(v))for v in g)for g in A.gates);rows=[]
                for g in sorted(A.gates,key=lambda g:sum(len(put(v))for v in g)):
                    f=fee+sum(len(put(v))for v in g)-gmin
                    if f>cap():continue
                    BM,best,R=box_search(C,oracle,g,f,best,BM,byte_cap=byte_cap,meter=M,score_cap=score_cap,frontier_cap=frontier_cap)
                    rows.append(dict(gate=g,**{k:v for k,v in R.items()if k!='upper'}))
                    if not R['complete']:raise Refuse(R['reason'])
                details.append(dict(memory_bits=A.s,word_cap=A.W,width=w,cap=B,closure=C.stats(),gates=rows))
    except Refuse as e:reason=str(e)
    return BM,best,dict(M.S,complete=reason is None,upper=best if reason is None else oracle,reason=reason,details=details,seconds=perf_counter()-st,retained_named=M.peak,evaluated_signature_cells=sum(A.evaluated_cells for A in architectures),raw_state_points=sum(A.raw_state_points for A in architectures))
