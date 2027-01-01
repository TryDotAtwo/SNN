"""Actual positive stopped-answer row fitting, source-only.

No fixed denominator grid. Actual primitive ULEB widths from the RTA1/RTA2
row codec, exact rational coordinate stationary roots, certified integer
box likelihood upper. Reserve1 count row loses <1/ln2 bits vs unrestricted
MLE; hence wider row fields cannot win a separately charged row tariff.
Shared table/code coupling handled by full model repricing in caller.
No raw, runtime or tests; named work/limb limits not hard AS.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from itertools import combinations
from math import gcd
from predictive_state_operations import Refused,ticks
from raw_typed_answer import AnswerRow,raw_base,compact_answer_wire
from causal_native_package import u,blob
from leaf_role_policy import deltas


def floor(x):return x.numerator//x.denominator
def ceil(x):return -floor(-x)
def clip(x,a,b):return max(a,min(b,x))

def product_bound(P,N,cap):
    """Exact rational source likelihood; bound unreduced bit sizes before
    exponentiation. No huge exact product forced by close directed ticks."""
    if sum(n*max(p.numerator.bit_length(),p.denominator.bit_length())for p,n in zip(P,N))>cap:raise Refused('actual answer likelihood product limb cap')
    q=F(1)
    for p,n in zip(P,N):q*=p**n
    return q

def log_value(P,N,bits):
    L=H=0
    for p,n in zip(P,N):
        if n:
            a,b=ticks(p,bits);L+=n*a;H+=n*b
    return L,H

def capped_mle(N,Q,mass):
    """Exact maximize sum n log(q) over 0<q<=Q,sum q<=mass.
    All observed counts positive. This is an optimistic probability
    relaxation, not a proper deployed row."""
    N=tuple(N);Q=tuple(map(F,Q));mass=min(F(mass),sum(Q,F(0)))
    if not N or len(N)!=len(Q)or min(N)<1 or min(Q)<=0 or mass<=0:raise ValueError('positive actual answer cap')
    A=[None]*len(N);S=sum(N);r=mass
    for j in sorted(range(len(N)),key=lambda j:Q[j]/N[j]):
        if Q[j]*S<r*N[j]:A[j]=Q[j];r-=Q[j];S-=N[j]
        else:break
    for i,a in enumerate(A):
        if a is None:A[i]=r*N[i]/S
    return tuple(A)

@dataclass(frozen=True)
class BoxResult:
    row:object
    score:object # absolute log probability ticks only
    upper:object
    complete:bool
    nodes:int

class Objective:
    def __init__(self,stats,answers,W,product_bits):
        self.stats=stats;self.answers=tuple(answers);I={w:i for i,w in enumerate(self.answers)}
        self.ids=tuple(I[w]for w,n in stats.counts);self.N=tuple(n for w,n in stats.counts);self.base=tuple(raw_base(w)for w,n in stats.counts);self.n=sum(self.N);self.W=W;self.bits=stats.bits;self.product_bits=product_bits
        if not self.ids or self.n<1:raise ValueError('actual positive source row counts')
        self.pos={j:i for i,j in enumerate(self.ids)}
    def prob(self,r,a,S):
        v=dict(zip(S,a));D=r+sum(a)
        return tuple((r*b+v.get(i,0))/D for i,b in zip(self.ids,self.base))
    def score(self,r,a,S):
        self.W.charge(len(self.N),kind='actual answer row likelihood');p=self.prob(r,a,S);return log_value(p,self.N,self.bits),p
    def compare(self,a,b):
        """Return strict exact likelihood order if possible, else compare
        robust lower ONLY as proposal. Caller never uses uncertain order
        to prune an upper."""
        s,p=a;t,q=b
        if s[0]>t[1]:return 1,True
        if s[1]<t[0]:return -1,True
        if p==q:return 0,True
        try:
            self.W.charge(len(self.N),kind='exact likelihood comparison');x=product_bound(p,self.N,self.product_bits);y=product_bound(q,self.N,self.product_bits)
            return (x>y)-(x<y),True
        except Refused:return (s[0]>t[0])-(s[0]<t[0]),False
    def row(self,x,S):return AnswerRow(x[0],tuple(zip(S,x[1:])))
    def cap_prob(self,lo,hi,S):
        L=sum(lo[1:]);U=sum(hi[1:]);Z={i:j+1 for j,i in enumerate(S)};P=[]
        for i,b in zip(self.ids,self.base):
            k=Z.get(i);a=hi[k]if k is not None else 0;c=L-(lo[k]if k is not None else 0)
            P.append(max(F(a+r*b,a+c+r)for r in(lo[0],hi[0])))
        mass=F(U+lo[0]*sum(self.base,F(0)),U+lo[0])
        return capped_mle(self.N,P,mass)
    def contract(self,lo,hi,S):
        """Keep at least one raw likelihood maximizer of integer box.
        Every interior extra coordinate optimum lies around exact linear
        derivative root. Range over other actual fields shrinks box.
        Increasing reserve cannot help if EVERY observed extra proportion
        throughout box dominates raw base; then fix minimum reserve.
        No all-alias/code claim; cumulative actual width tiers separately.
        """
        lo=list(lo);hi=list(hi);Z={i:j+1 for j,i in enumerate(S)}
        while True:
            before=tuple(lo),tuple(hi)
            if S and all(i in Z and F(lo[Z[i]],lo[Z[i]]+sum(hi[k]for k in range(1,len(hi))if k!=Z[i]))>=b for i,b in zip(self.ids,self.base)):hi[0]=lo[0]
            for j,i in enumerate(S,1):
                k=self.pos[i];n=self.N[k];b=self.base[k]
                if n==self.n:lo[j]=hi[j];continue
                c=n-self.n*b
                a=c*(lo[0]if c>=0 else hi[0])+n*sum(lo[k]for k in range(1,len(lo))if k!=j)
                z=c*(hi[0]if c>=0 else lo[0])+n*sum(hi[k]for k in range(1,len(hi))if k!=j)
                x=clip(floor(a/(self.n-n)),lo[j],hi[j]);y=clip(ceil(z/(self.n-n)),lo[j],hi[j]);lo[j]=min(x,y);hi[j]=max(x,y)
            self.W.charge(len(lo),kind='actual ticket derivative box contraction')
            if before==(tuple(lo),tuple(hi)):return tuple(lo),tuple(hi)
    def coordinate(self,x,lo,hi,S):
        """Whole observed source likelihood along ONE actual integer field.
        Extra derivative numerator linear; reserve normalized weight r/(r+A)
        gives concave likelihood, derivative sign monotone. Exact rational
        root or adjacent integer bracket, no integer-value sweep."""
        x=list(x);best=self.score(x[0],x[1:],S);exact=True
        while True:
            changed=False
            for j in range(len(x)):
                if lo[j]==hi[j]:continue
                if j:
                    k=self.pos[S[j-1]];n=self.N[k];b=self.base[k];C=x[0]+sum(x[1:])-x[j]
                    if n==self.n:Q=(hi[j],)
                    else:
                        r=F(n*C-self.n*x[0]*b,self.n-n);Q=(clip(floor(r),lo[j],hi[j]),clip(ceil(r),lo[j],hi[j]))
                else:
                    a=dict(zip(S,x[1:]));A=sum(x[1:])
                    if not A:Q=(lo[j],)
                    else:
                        def sign(r):
                            self.W.charge(len(self.N),kind='actual reserve derivative')
                            return sum((n*(b*A-a.get(i,0))/(a.get(i,0)+r*b)for i,n,b in zip(self.ids,self.N,self.base)),F(0))
                        if sign(lo[0])<=0:Q=(lo[0],)
                        elif sign(hi[0])>=0:Q=(hi[0],)
                        else:
                            l=lo[0];h=hi[0]
                            while h-l>1:
                                r=(l+h)//2
                                if sign(r)>=0:l=r
                                else:h=r
                            Q=(l,h)
                r=x[j];a0=best
                for v in set(Q):
                    if v==r:continue
                    z=list(x);z[j]=v;a=self.score(z[0],z[1:],S);d,ok=self.compare(a,best);exact&=ok
                    # Consistent proposal order: robust lower first,
                    # exact likelihood tie-break only when available.
                    # No mixed exact/fallback ordering cycle.
                    if a[0][0]>best[0][0]or a[0][0]==best[0][0]and ok and d>0:r=v;best=a
                if r!=x[j]:x[j]=r;changed=True
            if not changed:return tuple(x),best,exact
    def seeds(self,lo,hi,S):
        yield lo;yield hi
        if not S:return
        C=[self.N[self.pos[i]]for i in S];D=sum(C);t=min(F(hi[j+1]*D,n)for j,n in enumerate(C))
        A=tuple(clip(ceil(t*n/D),lo[j+1],hi[j+1])for j,n in enumerate(C))
        yield (lo[0],*A)
        if hi[0]!=lo[0]:yield(hi[0],*A)
        # Every coordinate-as-boundary offer, derived from actual width box.
        for j in range(1,len(lo)):
            z=list(A);z[j-1]=hi[j];yield(lo[0],*z)
    def fit_box(self,S,lo,hi,exact=True):
        S=tuple(S);lo=tuple(lo);hi=tuple(hi);nodes=0;best=None;bestx=None;ret=None;closed=None;resolved=True
        if len(lo)!=len(S)+1 or len(hi)!=len(lo)or min(lo)<1 or any(a>b for a,b in zip(lo,hi)):raise ValueError('actual finite positive ticket box')
        def upd(x,a):
            nonlocal best,bestx,resolved
            if best is None:best=a;bestx=x
            else:
                d,ok=self.compare(a,best);resolved&=ok
                if d>0:best=a;bestx=x
        def record(u):
            nonlocal closed
            closed=u if closed is None else max(closed,u)
        try:
            root=self.cap_prob(lo,hi,S);ret=log_value(root,self.N,self.bits)[1]
            lo,hi=self.contract(lo,hi,S)
            seen=set()
            for x in self.seeds(lo,hi,S):
                if x in seen:continue
                seen.add(x);y,a,_=self.coordinate(x,lo,hi,S);upd(y,a)
            def visit(a,b):
                nonlocal nodes,resolved
                if a!=b:a,b=self.contract(a,b,S)
                p=self.cap_prob(a,b,S);U=log_value(p,self.N,self.bits);nodes+=1;self.W.charge(len(a),kind='actual integer ticket box')
                if best is not None:
                    if U[1]<=best[0][0]:record(U[1]);return
                    if p==best[1]:record(U[1]);return
                    if self.product_bits:
                        try:
                            if product_bound(p,self.N,self.product_bits)<=product_bound(best[1],self.N,self.product_bits):record(best[0][1]);return
                        except Refused:pass
                if a==b:
                    v=self.score(a[0],a[1:],S);upd(a,v);record(v[0][1]);return
                if not exact:record(U[1]);resolved=False;return
                j=max((j for j in range(len(a))if a[j]<b[j]),key=lambda j:F(b[j],a[j]));m=(a[j]+b[j])//2
                L=list(a);H=list(b);H[j]=m;L[j]=m+1
                # Explore branch containing current best first.
                if bestx is not None and bestx[j]>m:visit(tuple(L),b);visit(a,tuple(H))
                else:visit(a,tuple(H));visit(tuple(L),b)
            visit(lo,hi)
        except (Refused,MemoryError,RecursionError):resolved=False
        if best is None:return BoxResult(None,None,ret,False,nodes)
        upper=max(best[0][1],closed if closed is not None else best[0][1])if resolved else max(best[0][1],ret if ret is not None else best[0][1])
        return BoxResult(self.row(bestx,S),best[0],upper,resolved,nodes)

@dataclass(frozen=True)
class Offer:
    row:AnswerRow
    raw:tuple
    legacy:int # actual row BLOB bytes
    compact:int # actual compact self-delimited row bytes

@dataclass(frozen=True)
class Frontier:
    offers:tuple
    best_legacy:Offer
    best_compact:Offer
    paid_upper:tuple
    complete:bool
    boxes:int


def widths(k,total):
    if k==1:
        if total>=1:yield(total,)
        return
    for w in range(1,total-k+2):
        for V in widths(k-1,total-w):yield(w,*V)

def supports(A):
    for k in range(len(A)+1):yield from combinations(A,k)

def row_lengths(r,n):return len(blob(r.wire())),len(compact_answer_wire(r,n))

def row_frontier(stats,answers,W,*,product_bits,records,exact=True,extra_rows=(),retain_aliases=False):
    """Actual finite cumulative width menu over EVERY observed support.

    Independently charged legacy row blob / compact row field: reserve1
    count witness has observed Q_y>=n_y/(N+1), regret <1/ln2<8 bits.
    Any row with >=1 extra physical byte cannot beat this witness's paid
    objective. Removing unobserved extra tickets only improves likelihood
    and cannot lengthen actual row codec. Thus width cutoff is mathematical
    for the independent row tariff, not an arbitrary max denominator.
    Cross-row sharing/physical assignment changes use caller full bank.
    `extra_rows` retained actual existing shared prototypes even if wider.
    """
    O=Objective(stats,answers,W,product_bits);bits=O.bits;scale=1<<bits;n=len(answers);countrow=AnswerRow.counts(stats,answers);L0=len(countrow.wire());C0=len(compact_answer_wire(countrow,n))
    L,C=L0,C0;A={};B=[None,None];U=[None,None];seen={};complete=True;boxes=0
    def add(r):
        if r in A:return A[r]
        W.charge(1+len(stats.counts),len(A)+len(seen),'actual row frontier witness');q=Offer(r,stats.score(r,answers),*row_lengths(r,n));A[r]=q
        for k,p in enumerate((q.legacy,q.compact)):
            fee=8*p*scale
            if B[k]is None or q.raw[0]-fee>B[k].raw[0]-8*(B[k].legacy if k==0 else B[k].compact)*scale:B[k]=q
        return q
    add(countrow);add(AnswerRow(1,()))
    for r in extra_rows:add(r)
    try:
        for S in supports(O.ids):
            overhead=len(u(len(S)))+len(deltas(S));d=n-len(S)
            # Each actual layout's own physical row length. Cumulative
            # rectangle covers its exact widths, allowing shorter rows.
            layouts=((0,L,overhead,False),(1,C,overhead,True),(1,C,d,True))
            for mode,cap,h,twice in layouts:
                for t in range(len(S)+1,cap-h+1):
                    for w in widths(len(S)+1,t):
                        W.charge(len(w),len(A)+len(seen),'actual row width rectangle')
                        hi=tuple(((1<<(7*x))-2)//2 if j==0 and twice else(1<<(7*x))-1 for j,x in enumerate(w));key=S,hi
                        if min(hi)<1:continue
                        nominal=h+t;p=len(u(nominal))+nominal if mode==0 else nominal
                        # Safe all-width paid upper if this exact tier
                        # cannot beat current independently priced witness.
                        Q=O.cap_prob((1,)*len(hi),hi,S);H=log_value(Q,O.N,bits)[1]+stats.old[1]-8*p*scale
                        q=B[mode];b=q.raw[0]-8*(q.legacy if mode==0 else q.compact)*scale
                        if H<=b:
                            U[mode]=H if U[mode]is None else max(U[mode],H);continue
                        R=seen.get(key)
                        if R is None:
                            if len(A)+len(seen)+1>records:raise Refused('actual row rectangle records')
                            R=O.fit_box(S,(1,)*len(hi),hi,exact);seen[key]=R;boxes+=R.nodes
                        if R.row is not None:add(R.row)
                        complete&=R.complete
                        z=H if R.upper is None else min(H,R.upper+stats.old[1]-8*p*scale)
                        U[mode]=z if U[mode]is None else max(U[mode],z)
    except (Refused,MemoryError,RecursionError):complete=False
    # Count-row dominance excludes wider independently charged fields;
    # any unfinished rectangle retain unrestricted MLE minus smallest row.
    mle=stats.upper(None,bits)
    for k in range(2):
        s=max(q.raw[1]-8*(q.legacy if k==0 else q.compact)*scale for q in A.values())
        U[k]=max(s,U[k]if U[k]is not None else s)
        if not complete:U[k]=max(U[k],mle-8*(3 if k==0 else min(2,1+n))*scale)
    # Only omit a row dominated simultaneously on BOTH actual row field
    # sizes and directed score. Existing alias prototypes always retained.
    Q=tuple(A.values());out=[];keep=set(extra_rows)|{B[0].row,B[1].row,countrow}
    for q in Q:
        if retain_aliases or q.row in keep or not any(z is not q and z.legacy<=q.legacy and z.compact<=q.compact and z.raw[0]>=q.raw[1]and (z.legacy<q.legacy or z.compact<q.compact or z.raw[0]>q.raw[1])for z in Q):out.append(q)
    return Frontier(tuple(out),B[0],B[1],tuple(U),complete,boxes)

