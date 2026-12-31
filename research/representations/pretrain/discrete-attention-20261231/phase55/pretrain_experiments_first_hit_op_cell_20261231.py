"""First-hit censor compiler for one tied deterministic op-cell edit.
All destination candidates exact neutral discounted reward in O(NK).
No full marginal likelihood equivalence claimed.
"""
from fractions import Fraction as F
from stable_residual import Residual,pack
from neutral_reset_library import FEE,direct_neutral

def _round(q):
    q=F(q);return (2*q.numerator+q.denominator)//(2*q.denominator)

def edit(M,group,state,dest):
    G=set(group);K=M.K
    if not G or any(not 0<=x<M.A for x in G)or not 0<=state<K or not 0<=dest<K:raise ValueError("op cell")
    f=[]
    for x,a in enumerate(M.ops):
        v=list(a)
        if x in G:v[state]=dest
        f.append(tuple(v))
    return Residual(M.tilt,M.gamma,M.initial,M.reset,f)

def error_bound(M,T,ell,D):
    """Uniform absolute error of rounded compiled reward for EVERY
    tied destination, no discount-width growth. Gamma1 finite path."""
    g=M.gamma;d=F(1,2*D)
    if g==1:return T.N*d
    B=max((abs(a)for q in ell.values()for a in q),default=F(0))/(1-g)
    E=d/(1-g)
    R=(d+g*E+g*E*B)/(1-g)
    V=E+E*B+R
    weight=sum(bool(y)for _,y in T.docs)+(1-g)*T.N
    return weight*V

def precision_for(M,T,ell,tol):
    tol=F(tol)
    if tol<=0:raise ValueError("tolerance")
    e=error_bound(M,T,ell,1);D=1
    while e/D>tol:D*=2
    return D

class HitCap(Exception):pass

class FirstHit:
    """Censor changed cell at its FIRST retained-path hit.
    Streaming reverse prep stores ALL K successor summaries only for
    each potential hit time, not every time/state row."""
    def __init__(self,M,T,ell,group,state,*,D=None,record_cap=None):
        self.M=M;self.T=T;self.ell=ell;self.G=frozenset(group);self.state=state;self.D=D
        K=M.K;g=M.gamma
        if not self.G or any(not 0<=x<M.A for x in self.G)or not 0<=state<K:raise ValueError("shared cell")
        if len({M.ops[x][state]for x in self.G})!=1:raise ValueError("incumbent cell not tied")
        if D is not None and(type(D)!=int or D<1):raise ValueError("precision")
        hits=sum(x in self.G for _,y in T.docs for x in y)
        # Explicit logical hit-successor record budget, not hard RSS.
        if record_cap is not None and hits*K>record_cap:raise HitCap("declared logical hit record cap")
        self.events=[];self.W=[];self.C=F(0);self.updates=0;self.source_terms=0;self.max_value_bits=0;self.max_discount_bits=0;self.hits=hits
        scale=1 if D is None else D
        def accum(a,h,d,w):
            for z,q in enumerate(w):
                if not q:continue
                self.C+=q*a[z]/scale
                if h[z]>=0:self.W[h[z]]+=q*d[z]/scale
                self.source_terms+=1
        def width(x):
            return max(abs(x.numerator).bit_length(),x.denominator.bit_length())if isinstance(x,F)else abs(x).bit_length()
        for bs,ys in T.docs:
            A=[F(0)if D is None else 0 for _ in range(K)];H=[-1]*K;Q=[F(0)if D is None else 0 for _ in range(K)]
            for b,x in zip(reversed(bs),reversed(ys)):
                # Current reset event sources V_{t+1}; must aggregate
                # before current observed byte's operation transition.
                accum(A,H,Q,tuple((1-g)*a for a in M.reset[x]))
                hit=x in self.G
                if hit:
                    i=len(self.events)
                    self.events.append((F(ell[b,x][state]),tuple(A),tuple(H),tuple(Q)))
                    self.W.append(F(0))
                a=[];h=[];q=[]
                for z in range(K):
                    if hit and z==state:
                        a.append(F(0)if D is None else 0);h.append(i);q.append(F(1)if D is None else D)
                    else:
                        j=M.ops[x][z]
                        v=F(ell[b,x][z])+g*A[j]if D is None else _round(F(ell[b,x][z])*D+g*A[j])
                        w=g*Q[j]if D is None else _round(g*Q[j])
                        a.append(v);h.append(H[j]);q.append(w if H[j]>=0 else(F(0)if D is None else 0))
                    self.max_value_bits=max(self.max_value_bits,width(a[-1]));self.max_discount_bits=max(self.max_discount_bits,width(q[-1]))
                A,H,Q=a,h,q;self.updates+=K
            accum(A,H,Q,M.initial)
        assert len(self.events)==hits
        self.err=F(0)if D is None else error_bound(M,T,ell,D)
        self.scale=scale
    def score(self,j):
        if not 0<=j<self.M.K:raise ValueError("destination")
        R=[];g=self.M.gamma;D=self.D
        for v,A,H,Q in self.events:
            q=A[j]
            if H[j]>=0:
                assert H[j]<len(R)
                q+=Q[j]*R[H[j]] if D is None else F(Q[j]*R[H[j]],D)
            R.append(v+g*q if D is None else _round(v*D+g*q))
        return self.C+sum(w*r/self.scale for w,r in zip(self.W,R))
    def all(self):
        return tuple(self.score(j)for j in range(self.M.K))
    def stats(self):
        return {"potential_hits":self.hits,"prep_updates":self.updates,"source_terms":self.source_terms,"candidate_hit_updates":self.hits*self.M.K,"logical_hit_successors":self.hits*self.M.K,"max_A_width_bits":self.max_value_bits,"max_discount_width_bits":self.max_discount_bits,"precision":self.D,"uniform_error":self.err}

def scores(M,T,ell,group,state,*,D=None,record_cap=None,direct_if_cap=True):
    try:
        C=FirstHit(M,T,ell,group,state,D=D,record_cap=record_cap)
        return C.all(),C.err,C.stats()|{"method":"first_hit"}
    except HitCap:
        if not direct_if_cap:return None,None,{"method":"unresolved_logical_record_cap"}
        # Generic exact direct fallback, charge full actual replays.
        W=tuple(direct_neutral(edit(M,group,state,j),T,ell)for j in range(M.K))
        return W,F(0),{"method":"direct_exact_fallback","candidate_replays":M.K}

def choose(M,T,ell,group,state,wire_cap,*,D=None,record_cap=None,direct_if_cap=True,allow_off=False,exact_fallback=False):
    """All candidate scores, actual code, exact neutral objective or
    interval-resolved best/improvement. No full marginal accept."""
    G=tuple(sorted(set(group)));inc=M.ops[G[0]][state]
    S,e,stat=scores(M,T,ell,G,state,D=D,record_cap=record_cap,direct_if_cap=direct_if_cap)
    if S is None:return {"status":"unresolved_resources"}|stat
    rows=[]
    for j,L in enumerate(S):
        Q=edit(M,G,state,j);cp=pack(Q)
        if len(cp)<=wire_cap:rows.append((L-FEE*len(cp),j,cp,Q))
    if allow_off:rows.append((F(0),None,b'',None))
    if not rows:return {"status":"no_feasible_offered_edit"}|stat
    best=min(rows,key=lambda x:(-x[0],len(x[2]),x[2]));i=best[1]
    lo=best[0]-(e if i is not None else 0)
    upper=max(x[0]+(e if x[1] is not None else 0)for x in rows)
    strict=all(lo>x[0]+(e if x[1] is not None else 0)for x in rows if x is not best)
    # Exact tie canonical handled by measured key when e=0.
    resolved=e==0 or strict
    if not resolved and exact_fallback:
        z=choose(M,T,ell,G,state,wire_cap,D=None,record_cap=record_cap,direct_if_cap=direct_if_cap,allow_off=allow_off,exact_fallback=False)
        return z|{"approx_prep_before_fallback":stat}
    incrow=next((x for x in rows if x[1]==inc),None)
    improves=incrow is not None and best[1]!=inc and lo>incrow[0]+e
    return {"status":"exact_or_certified_best"if resolved else"interval_unresolved_best","model":best[3],"checkpoint":best[2],"bytes":len(best[2]),"destination":i,"measured_margin":best[0],"lower":lo,"upper":upper,"strict_improvement_over_incumbent":improves,"candidate_count":len(rows),"incumbent_dest":inc}|stat
