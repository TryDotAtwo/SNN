"""Complete-source upper for arbitrary linked additive clock edits.

Fixed actual positive score guard bank; an integer clock box gives a
relative distance interval for every actual prior count-vector class.
Compute exact MIN/MAX score on that integer interval (relaxes gaps in
attainable distances). Relax class weights independently inside these
ranges. The exact maximal normalized target H/N is obtained by starting
all minimum weights and adding full optional class mass in descending
class hit ratio while the average rises. Positive reserve retained.
This is stronger than granting arbitrary unbounded score per class.
Combine fixed actual recipe weights and same complete accepted B signed
delta, per-event maximum (shared clock globally relaxed). Source owner
can stream any partial box bound or reuse actual row tape; no forced
full source retention, no all-order-sensitive-position claim.

Exact guard saturation at cap=T+1 gives finite integer clock domains.
Physical minimum for the declared LDC1 codec: choose default wherever
admitted, otherwise smallest admitted increment; optional nonneutral
constraint needs cheapest one override. No fee assumption for another
codec. Actual full source replay still needed for a feasible clock.
"""
from fractions import Fraction as F
from bisect import bisect_left,bisect_right
from learned_causal_clock import Clock,Score,Donor,Model,weighted
from latent_rule_provenance import Arena


class Ranges:
    def __init__(self,score):
        if not isinstance(score,Score):raise ValueError('actual fixed positive relative-score guard bank')
        self.score=score;self.cap=score.cap;D={0}
        for g,v in score.guards:
            if g.op in(0,2):D.add(g.threshold)
            if g.op in(0,1):D.add(g.threshold+1)
        self.points=tuple(sorted(D));self.weights=tuple(score.weight(d)for d in self.points)
    def __call__(self,l,h):
        if type(l)is not int or type(h)is not int or not 0<=l<=h:raise ValueError('actual integer relative distance interval')
        a,b=min(l,self.cap),min(h,self.cap);i=bisect_right(self.points,a)-1;j=bisect_right(self.points,b);V=self.weights[i:j];return min(V),max(V)


def domains_for(clock,score,domains):
    if not isinstance(clock,Clock)or not isinstance(score,Score):raise ValueError('actual same fixed clock/guard contract')
    D={}
    for e,(a,b)in dict(domains).items():
        if type(e)is not int or e<0 or type(a)is not int or type(b)is not int or not 0<=a<=b:raise ValueError('actual additive integer increment domain')
        D[e]=(min(a,score.cap),min(b,score.cap))
    return D


def distance_range(counts,clock,domain,cap):
    a=b=0
    for e,n in counts:
        l,h=domain.get(e,(min(clock.get(e),cap),)*2);a=min(cap,a+l*n);b=min(cap,b+h*n)
    return a,b


def local_max(classes,L):
    """classes = (exact all mass n, exact hit h, integer min/max score).
    Every class receives one independently relaxed positive weight.
    Sorting only actual positive-hit optional classes is sufficient.
    """
    N=H=F(0);V=[]
    for n,h,l,u in classes:
        if not 0<=h<=n or type(l)is not int or type(u)is not int or not 1<=l<=u:raise ValueError('actual positive class weight box')
        if not n:continue
        N=L.qadd(N,L.qmul(n,l));H=L.qadd(H,L.qmul(h,l));L.charge(1,kind='actual positive score class box')
        if u>l and h:V.append((L.qdiv(h,n),L.qmul(u-l,n),L.qmul(u-l,h)))
    if not N:return None
    L.charge(len(V)*max(1,len(V).bit_length()),kind='actual local fractional class ordering');V.sort(reverse=True);r=L.qdiv(H,N)
    for p,n,h in V:
        if p<=r:break
        N=L.qadd(N,n);H=L.qadd(H,h);r=L.qdiv(H,N)
    return r


def event_upper(B,rows,weights,score,clock,domains,L,G,*,ranges=None):
    """One actual full prior donor table, complete previous target B.
    Returns exact upper ratio and exact actual old dynamic subtotal;
    caller sum directed log upper, actual full source extent.
    """
    B=L.pair(B);weights=tuple(map(F,weights));D=domains_for(clock,score,domains);S=Ranges(score)if ranges is None else ranges
    if S.score!=score or len(rows)!=len(weights)or not weights or min(weights)<0 or not sum(weights)<1:raise ValueError('actual fixed accepted recipe weights/source score')
    base=delta=F(0);H0=Arena(G)
    try:
        for p,R in zip(weights,rows):
            if not p:continue
            if type(R)is not tuple:raise ValueError('actual complete immutable donor occurrences')
            n,h,_=weighted(clock,score,R,L,retain=False)
            if not n:continue
            q=L.qdiv(h,n);base=L.qadd(base,L.qmul(p,q));C={}
            for r in R:
                if not isinstance(r,Donor):raise ValueError('actual complete count-vector donor')
                if not r.mass:continue
                v=r.counts
                if v not in C:H0.add(3+len(v));C[v]=(F(0),F(0))
                a,b=C[v];C[v]=(L.qadd(a,r.mass),L.qadd(b,r.hit))
            def cls():
                for v,(a,b)in C.items():
                    lo,hi=S(*distance_range(v,clock,D,S.cap));yield a,b,lo,hi
            H0.add(3*len(C));u=local_max(cls(),L)
            if u is None:raise ArithmeticError('actual active positive class score')
            delta=L.qadd(delta,L.qmul(p,L.qsub(u,q)))
        if base>=B[1]:raise ValueError('actual accepted positive old reserve inconsistent with current donor score')
        r=L.qadd(1,L.qdiv(delta,B[1]if delta<0 else B[0]))
        if r<=0:raise ArithmeticError('actual complete positive candidate clock target law')
        return r,base
    finally:H0.close()


def minimum_model(old,clock,score,domains,*,active_only=False):
    """Exact minimum full LDC1 bytes over the declared independent
    integer increment domains, all other clock cells unchanged.
    Model(old,clock) actual outer code; requires actual same old guard
    score (proof of physical minimum only for this codec).
    """
    from positional_donor_model import Model as LDP
    if Score.from_LDP(LDP.read(old))!=score or type(active_only)is not bool:raise ValueError('actual same LDP1 fixed score codec context')
    C=clock.saturated(score.cap);D=domains_for(C,score,domains);E={e:(C.default if a<=C.default<=b else a)for e,(a,b)in D.items()};X=C.replace(E);M=Model(old,X)
    if not active_only or not X.neutral:return M
    R=[]
    for e,(a,b)in D.items():
        c=a+int(a==C.default)
        if c<=b:R.append(Model(old,X.replace(((e,c),))))
    return min(R,key=lambda M:(len(M.wire()),M.wire()),default=None)
