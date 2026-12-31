"""Joint multi-head/multi-candidate exact recurrence lattice.
Stack arbitrary finite same-input/value domains as additional readouts;
common integral recurrence LCM and shared minimal lattice; complete
code-priced tied candidate tape scoring with exact fallback.
"""
from fractions import Fraction as F
from collections import Counter
from time import perf_counter
import pretrain_native_shared_lattice_20261231 as C
import pretrain_native_shared_lattice_deploy_20261231 as D
import pretrain_native_rational_relative_20261231 as A
import pretrain_native_rational_relative_deploy_20261231 as R
import pretrain_native_fresh_lexical_20261231 as L
from pretrain_native_conditioned_batch_20261231 import power_terms,compare_scores

def trim(p):
    p=list(p)
    while p and not p[-1]:p.pop()
    return tuple(p)
def divmod_poly(a,b):
    if not b:raise ZeroDivisionError('polynomial')
    a=list(a);Q=[F(0)]*max(0,len(a)-len(b)+1)
    for i in range(len(Q)-1,-1,-1):
        x=a[i+len(b)-1]/b[-1];Q[i]=x
        if x:
            for j,y in enumerate(b):a[i+j]-=x*y
    return trim(Q),trim(a)
def mul(a,b):
    z=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            if x and y:z[i+j]+=x*y
    return trim(z)
def gcd_poly(a,b):
    while b:a,b=b,divmod_poly(a,b)[1]
    return tuple(x/a[-1] for x in a) if a else ()
def lcm_poly(a,b):
    g=gcd_poly(a,b);q,r=divmod_poly(a,g);assert not r
    z=mul(q,b);return tuple(x/z[-1] for x in z)

def stack(kernels):
    """Query rows may represent heads or distinct tied candidates.
    Shared external key/value tape fixed. Unequal head-specific raw
    encoders must be compiled into the common event alphabet first."""
    t=perf_counter();V=tuple(kernels)
    if not V or any((x.K,x.A)!=(V[0].K,V[0].A) for x in V):raise ValueError('common key/value domains')
    p=(F(1),);off=[];q=0
    for M in V:p=lcm_poly(p,M.p);off.append(q);q+=M.Q
    r=len(p)-1;I=[];P=[]
    for M in V:
        for q in range(M.Q):
            I.append(tuple(M.values(q,k,r) for k in range(M.K)));P.append(M.prior[q])
    M=R.Kernel(p,tuple(I),tuple(P))
    return M,tuple(off),dict(common_degree=r,independent_sum_companion_coordinates=sum(x.Q*x.r for x in V),
                             stacked_companion_coordinates=M.Q*r,head_query_count=M.Q,source_degrees=tuple(x.r for x in V),
                             seconds=perf_counter()-t)

def structural_factors(M):
    """Known good positive integer graph annihilator from maximum
    local factor multiplicity along a condensation path. NOT minimal
    recurrence in general. Disjoint cycles do not need repeated factors."""
    import pretrain_native_relative_kernel_20261231 as W
    from collections import defaultdict
    M0,_=W.trim(M);G=W.Growth(M0)
    if not G.polynomial:raise L.Limit('not positive polynomial graph')
    D=[]
    for g,V in enumerate(G.cycle_order):
        q=defaultdict(int)
        for j in G.cross[g]:
            for k,x in D[j].items():q[k]=max(q[k],x)
        if G.unit[g]:
            for m in A.divisors(len(V)):q[m]+=1
        else:q[0]+=1 # factor x for acyclic singleton
        D.append(dict(q))
    out=defaultdict(int)
    for q in D:
        for m,x in q.items():out[m]=max(out[m],x)
    return M0,dict(out)
def factors_polynomial(factors):
    p=(F(1),)
    for m,n in sorted(factors.items()):
        if not m:b=(F(0),F(1))
        else:
            z=m;d=m;t=2
            while t*t<=z:
                if z%t==0:
                    d-=d//t
                    while z%t==0:z//=t
                t+=1
            if z>1:d-=d//z
            b=tuple(map(F,A.cyclotomic(m,d)[0]))
        for _ in range(n):p=mul(p,b)
    return p
def positive_kernels(models):
    """Direct exact structural recurrence compilation for already
    positive-integer polynomial operators; avoid rational Hankel
    minimization which can dominate a one-off training batch.
    """
    import pretrain_native_relative_kernel_20261231 as W
    t=perf_counter();V=[];ops=0;info=[]
    for M in models:
        X,f=structural_factors(M);p=factors_polynomial(f);r=len(p)-1
        I=[[[] for k in range(X.K)] for q in range(X.Q)]
        for k,u in enumerate(X.U):
            from collections import defaultdict
            v=dict(u);z=defaultdict(int)
            for d in range(r+1):
                if p[d]:
                    a=int(p[d]);assert F(a)==p[d]
                    for i,w in v.items():z[i]+=a*w;ops+=2
                if d<r:
                    for q,a in enumerate(X.R):I[q][k].append(F(sum(w*v.get(i,0) for i,w in a)));ops+=2*len(a)
                    ops+=2*sum(len(X.P[i]) for i in v);v=W.scalar_step(X.P,v)
            if any(z.values()):raise ArithmeticError('structural annihilator residual')
        K=R.Kernel(p,tuple(tuple(tuple(v) for v in a) for a in I),X.prior)
        info.append(dict(source_states=M.n,trimmed_states=X.n,annihilator=p,factors=f))
        V.append(K)
    return tuple(V),dict(models=info,integer_window_core=ops,seconds=perf_counter()-t)

def stack_positive(models):
    import pretrain_native_relative_kernel_20261231 as W
    V=tuple(models)
    if not V or any((x.K,x.A)!=(V[0].K,V[0].A) for x in V):raise ValueError('shared positive domains')
    P=[];U=[[] for _ in V[0].U];R0=[];prior=[];off=[]
    for M in V:
        z=len(P);off.append(len(R0));v=lambda a:tuple((i+z,w) for i,w in a)
        P.extend(v(a) for a in M.P)
        for k,u in enumerate(M.U):U[k].extend(v(u))
        R0.extend(v(a) for a in M.R);prior.extend(M.prior)
    return W.Model(tuple(P),tuple(map(tuple,U)),tuple(R0),tuple(prior)),tuple(off)

def positive_copy(M):
    """Dual to outgoing sum-lumping: merge state *functions equal on
    all zero-state shared input histories*, not arbitrary initial state.
    Exact impulse profiles of first r0 lags, where structural p0 kills
    A, suffice. Representative incoming row, aggregate all read weights.
    Retains positive integer graph and polynomial growth on live states.
    """
    import pretrain_native_relative_kernel_20261231 as W
    from collections import defaultdict
    t=perf_counter();X,f=structural_factors(M);p=factors_polynomial(f);r=len(p)-1;n=X.n
    P=(0,)*n;live=[False]*n;checks=ops=0
    for u in X.U:
        v=dict(u);z=defaultdict(int)
        for d in range(r+1):
            if p[d]:
                a=int(p[d])
                for i,w in v.items():z[i]+=a*w;ops+=2
            if d<r:
                # Incremental partition suffices, no dense n*K*r
                # retained profile table. No stop on rank plateau.
                D={};Q=[]
                for i,c in enumerate(P):
                    w=v.get(i,0);live[i]|=bool(w);k=c,w;D.setdefault(k,len(D));Q.append(D[k]);checks+=1
                P=tuple(Q);ops+=2*sum(len(X.P[i]) for i in v);v=W.scalar_step(X.P,v)
        if any(z.values()):raise ArithmeticError('copy quotient observable recurrence')
    C={}
    for i,g in enumerate(P):
        if live[i]:C.setdefault(g,[]).append(i)
    V=tuple(C[g] for g in sorted(C));ix={i:j for j,M0 in enumerate(V) for i in M0}
    incoming=[[] for _ in X.P]
    for i,R0 in enumerate(X.P):
        for j,w in R0:
            if i in ix and j in ix:incoming[j].append((ix[i],w))
    out=[[] for _ in V];rep=[]
    for g,M0 in enumerate(V):
        # All representative rows have same reachable function, even if
        # algebraically different off the reachable subspace. Choose
        # lowest actual static weighted-add core proxy (then literal row
        # coefficient bits). Not globally minimal physical layout.
        candidates=[(W.vec(incoming[i],len(V)),i) for i in M0]
        a,i=min(candidates,key=lambda z:(sum(1+(w!=1) for j,w in z[0]),sum(w.bit_length() for j,w in z[0]),z[1]))
        rep.append(i)
        for h,w in a:out[h].append((g,w))
    U=[]
    for u in X.U:
        a=dict(u);U.append(tuple((g,a[i]) for g,i in enumerate(rep) if a.get(i,0)))
    R0=tuple(W.vec(((ix[i],w) for i,w in a if i in ix),len(V)) for a in X.R)
    Z=W.Model(tuple(map(tuple,out)),tuple(U),R0,X.prior);Z0,_=W.trim(Z)
    if not W.Growth(Z0).polynomial:raise ArithmeticError('positive functional quotient growth')
    return Z,dict(source_states=M.n,observable_states=n,copy_classes=Z.n,representatives=tuple(rep),annihilator=p,
                  weighted_window_checks=checks,integer_window_ops=ops,seconds=perf_counter()-t)

def model_score(factors,bits):
    return power_terms(((F(a,b),n) for (a,b),n in factors.items()),bits)
def diff(a,b):
    D=dict(a)
    for i,w in b:D[i]=D.get(i,0)-w
    return tuple(sorted((i,w) for i,w in D.items() if w))
class ReadForest:
    """Minimum spanning tree of exact signed row differences in a
    declared same-state readout batch, root=direct evaluation. Optimal
    scalar add/mul proxy WITHIN this dependency-tree family, not all
    possible arithmetic circuits. Prior differences included.
    """
    def __init__(self,M,queries,max_cache_records=None,total_first=False):
        t=perf_counter();self.M=M;self.Q=tuple(queries);n=len(self.Q);A0=M.A;self.edges=[];self.total_first=total_first
        self.prior=tuple((sum(v),)+v[:-1] if total_first else v for v in M.prior)
        if not n:raise ValueError('nonempty read group')
        def cost(d,p=()):return A0*sum(1+(abs(w)!=1) for i,w in d)+sum(bool(x) for x in p)
        best=[(cost(M.R[q]),-1,M.R[q],()) for q in self.Q];star=sum(x[0] for x in best);left=set(range(n));checks=0
        while left:
            j=min(left,key=lambda j:(best[j][0],best[j][1],j));z,parent,d,p=best[j];left.remove(j);self.edges.append((j,parent,d,p,z))
            q=self.Q[j]
            for i in left:
                r=self.Q[i];D=diff(M.R[r],M.R[q]);P=tuple(a-b for a,b in zip(self.prior[r],self.prior[q]));c=cost(D,P);checks+=1
                if c<best[i][0]:best[i]=(c,j,D,P)
        refs=sum(len(d) for j,p,d,u,z in self.edges);coords={i for j,p,d,u,z in self.edges for i,w in d}
        self.cache=refs>len(coords) and (max_cache_records is None or len(coords)*A0<=max_cache_records)
        self.info=dict(star_core_ops=star,tree_core_ops=sum(x[-1] for x in self.edges),pair_checks=checks,
                       state_coordinate_refs=refs,distinct_state_coordinates=len(coords),cache=self.cache,
                       edge_records=refs,seconds=perf_counter()-t)
    def execute(self,state):
        if state.M is not self.M:raise ValueError('read forest state')
        M=self.M;A0=M.A;V=[None]*len(self.Q);cache={}
        for j,p,d,u,z in self.edges:
            if p>=0 and not d and not any(u):V[j]=V[p];continue
            out=list(self.prior[self.Q[j]] if p<0 else V[p])
            if p>=0:
                for c,w in enumerate(u):
                    if w:out[c]+=w;state.ops+=1
            for i,w in d:
                v=cache.get(i) if self.cache else None
                if v is None:
                    v=state._get(i) if self.total_first else tuple(state._get(i,c) for c in range(A0))
                    if self.cache:cache[i]=v
                if w==1:
                    for c,x in enumerate(v):out[c]+=x;state.ops+=1
                elif w==-1:
                    for c,x in enumerate(v):out[c]-=x;state.ops+=1
                else:
                    for c,x in enumerate(v):out[c]+=w*x;state.ops+=2
            V[j]=tuple(out)
        if self.total_first:
            W=[];cache={}
            for v in V:
                if v not in cache:cache[v]=v[1:]+(v[0]-sum(v[1:]),);state.ops+=A0
                W.append(cache[v])
            V=W
        if any(x<=0 for v in V for x in v):raise ValueError('nonnegative kernel contract violated at query')
        return tuple(V)

def score_shared(kernels,tape,wire_bits,return_probabilities=False,max_precision_bits=None,max_product_bits=None,share_reads=True,max_read_cache_records=None,**kwargs):
    """All kernels on same exogenous key/value/query/target tape (same
    query domain per candidate). Actual per-candidate inference code
    bits supplied by caller; joint scratch model/compute separately
    reported, not mistaken for candidate deployment code.
    """
    t=perf_counter();V=tuple(kernels);tape=tuple(tape);H=len(tape)
    if not V or len(wire_bits)!=len(V) or any(x.Q!=V[0].Q for x in V) or any(type(b) is not int or b<0 for b in wire_bits):raise ValueError('candidate tape / physical price')
    for k,y,q,z in tape:
        V[0].check(k,y);V[0].query(q)
        if type(z) is not int or not 0<=z<V[0].A:raise ValueError('target')
    M,off,j=stack(V);o,plan=D.plan(M,H,queries=H*len(V),**kwargs)
    Cnt=[Counter() for _ in V];prob=[[] for _ in V];norm_ops=0;s=perf_counter();forests={};read_uses=Counter()
    for k,y,q,z in tape:
        o.step(k,y)
        if share_reads and isinstance(o,D.Packed):
            if q not in forests:forests[q]=ReadForest(o.M,tuple(x+q for x in off),max_read_cache_records)
            N=forests[q].execute(o);p0=tuple(F(v[z],sum(v)) for v in N);read_uses[q]+=1
        else:p0=tuple(o.law(x+q)[z] for x in off)
        for i,p in enumerate(p0):
            Cnt[i][(p.numerator,p.denominator)]+=1;norm_ops+=M.A
            if return_probabilities:prob[i].append(p)
    loop=perf_counter()-s;S=tuple(model_score(c,b) for c,b in zip(Cnt,wire_bits));w=0
    for i,s0 in enumerate(S[1:],1):
        if compare_scores(s0,S[w],max_precision_bits,max_product_bits)['order']==1:w=i
    U=[]
    for i,s0 in enumerate(S):
        if i==w:continue
        q=compare_scores(s0,S[w],max_precision_bits,max_product_bits)['order']
        if q is None or q==1 or q==0 and i<w:U.append(i)
    return dict(status='certified' if not U else 'unresolved',winner=w if not U else None,witness=w,unresolved=tuple(U),
                scores=S,probabilities=tuple(map(tuple,prob)) if return_probabilities else None,stack=j,plan=plan,deployed_scratch=o.report(),
                normalization_count_proxy=norm_ops,read_forests=tuple(dict(query=q,uses=read_uses[q],**f.info) for q,f in sorted(forests.items())),score_records=sum(map(len,Cnt)),
                score_integer_bits=sum(a.bit_length()+b.bit_length()+n.bit_length() for c in Cnt for (a,b),n in c.items()),
                loop_seconds=loop,seconds=perf_counter()-t)

def score_positive_shared(models,tape,wire_bits,return_probabilities=False,share_reads=True,max_read_cache_records=None,**kwargs):
    """Strong positive functional-copy quotient control/alternative.
    Same full all-use score, not sharing only outgoing row signatures.
    """
    import pretrain_native_relative_packed_20261231 as P0
    t=perf_counter();V=tuple(models);tape=tuple(tape);H=len(tape)
    if not V or len(wire_bits)!=len(V) or any(x.Q!=V[0].Q for x in V) or any(type(b) is not int or b<0 for b in wire_bits):raise ValueError('candidate tape')
    for k,y,q,z in tape:
        V[0].check_event(k,y);V[0].check_query(q)
        if type(z) is not int or not 0<=z<V[0].A:raise ValueError('target')
    X,off=stack_positive(V);Z,meta=positive_copy(X)
    o,plan=P0.plan(Z,H,queries=H*len(V),**kwargs);Cnt=[Counter() for _ in V];prob=[[] for _ in V]
    forests={};uses=Counter();s=perf_counter()
    for k,y,q,z in tape:
        o.step(k,y)
        if share_reads and isinstance(o,P0.Packed):
            if q not in forests:forests[q]=ReadForest(o.M,tuple(x+q for x in off),max_read_cache_records,total_first=True)
            Y=forests[q].execute(o);uses[q]+=1
        else:Y=tuple(o.counts(x+q) for x in off)
        for i,v in enumerate(Y):
            p=F(v[z],sum(v));Cnt[i][(p.numerator,p.denominator)]+=1
            if return_probabilities:prob[i].append(p)
    loop=perf_counter()-s;T=tuple(model_score(c,b) for c,b in zip(Cnt,wire_bits));w=0
    for i,x in enumerate(T[1:],1):
        if compare_scores(x,T[w])['order']==1:w=i
    return dict(winner=w,scores=T,probabilities=tuple(map(tuple,prob)) if return_probabilities else None,
                copy=meta,plan=plan,scratch=o.report(),read_forests=tuple(dict(query=q,uses=uses[q],**f.info) for q,f in sorted(forests.items())),
                loop_seconds=loop,seconds=perf_counter()-t,score_records=sum(map(len,Cnt)))
