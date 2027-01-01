"""Optional vectorized EM proposal for exact joint perspective upper.

Numerical midpoint only to choose a feasible reference; NEVER source
score, exclusion, convergence proof or observed probability claim.
Actual rational positive reserve ticket point then exact directed
Panel.gradient tangent over the complete perspective polytope.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import ceil,isfinite,log
from time import perf_counter
from collections import Counter
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


def rational_point(P,a,w,D):
    """Round actual finite numeric feasible point, not true optimizer.
    Every positive simplex coordinate retained from below by
    multiplicative (1+field_count/D)^-1; positive old ticket even at
    boundary. Gate and class factors jointly lose <8 raw bits vs
    that numeric point when D>3N(K+3)/16 (exact binary64 values).
    """
    a=F(float(a))
    def simplex(A,old_reserve=True):
        A=tuple(F(float(x))for x in A);z=sum(A,F(0))
        if z<=0 or min(A)<0:raise Refused('numeric feasible simplex unresolved')
        T=[ceil(D*x/z)for x in A]
        if old_reserve:T[0]=max(1,T[0])
        return tuple(F(x,sum(T))for x in T)
    q=simplex((1-a,a));rate=q[1]
    if not rate:
        return P.point(0)
    R=[]
    for c,v in zip(P.keys,w):
        x=simplex(v);R.append((c,tuple(rate*t for t in x)))
    return P.point(rate,R)


@dataclass(frozen=True)
class Result:
    panel:object
    point:object
    gradient:object
    offers:tuple
    stats:dict


def em_upper(P,initial_rate,*,fee_floor=0,required=0,seconds=None,gradient=None):
    """Optional source-ready proposal route. Gate/row EM on actual
    sparse class observation incidence; exact tangent verification
    prior to any physical pruning. The optional local time budget
    must leave the caller's exact gradient and remaining fitting work.
    An optional gradient callback is certified by the actual caller
    for this same immutable panel and exact feasible point (native or
    directed reference). Default always the reference.
    """
    import numpy as np
    a=float(F(initial_rate));L=P.L;W=P.W;N=len(P.rows);C=len(P.keys);K=P.K;M=sum(len(f.classes)for f in P.rows);S=P.S
    if not 0<a<1 or seconds is not None and (not isfinite(seconds)or seconds<=0):raise ValueError('actual positive initial proposal rate/time')
    # Existing exact neutral tangent first; always retain it on optional
    # numerical failure. This is a real all-rate source certificate.
    grad=P.gradient if gradient is None else gradient
    p0=P.point(0);g0=grad(p0)
    if g0.upper-fee_floor<=required:return Result(P,p0,g0,(),dict(route='exact neutral tangent',iterations=0))
    A=Arena(L);t=perf_counter();end=W.end if seconds is None else min(W.end,t+seconds);D=1+3*P.N*(K+3)//16
    stats=Counter();reason=None;best=None;best_value=-float('inf')
    try:
        # Actual named numeric array geometry, not Python allocator/AS
        # or every NumPy temporary. Hard physical cap remains caller.
        A.add(12*N+10*M+8*C*(K+1));I={c:i for i,c in enumerate(P.keys)}
        fi=np.empty(M,dtype=np.int64);ci=np.empty(M,dtype=np.int64);yi=np.empty(M,dtype=np.int64)
        coef=np.empty(M,dtype=np.float64);lit=np.empty(M,dtype=np.float64);empty=np.zeros(N);count=np.empty(N);j=0
        for i,f in enumerate(P.rows):
            W.charge(1+len(f.classes),kind='actual sparse numeric perspective proposal preparation')
            p=sum(f.current,F(0))/2;b=sum(f.old_answer,F(0))/2;count[i]=float(f.count)
            if not f.n:empty[i]=float(sum(f.old,F(0))/2/p)
            for c,h in f.classes:
                fi[j]=i;ci[j]=I[c];yi[j]=f.target+1;coef[j]=float(F(h,f.n)/p);lit[j]=float(F(h,f.n)/(p*b));j+=1
        if j!=M or not all(np.isfinite(x).all()for x in(coef,lit,empty,count))or np.any(count<=0):
            raise Refused('actual numeric midpoint range unresolved')
        # Deterministic interior optimization initialization, not a
        # statistical prior. Include only actual observed target
        # experts per class plus positive old reserve.
        w=np.zeros((C,K+1))
        if C:w[:,0]=1.;w[ci,yi]=1.;w/=w.sum(axis=1)[:,None]
        slot=ci*(K+1)+yi;nn=float(count.sum());seen=set();it=0
        # Keep explicit named gradient reserve; wall cap root decides.
        grad_work=N+M;cost=4*N+7*M+5*C*(K+1)+1
        def evaluate(a,w):
            d=np.zeros(N)
            if M:d=np.bincount(fi,weights=coef*w[ci,0]+lit*w[ci,yi],minlength=N)
            d+=empty;R=(1-a)+a*d
            if not np.isfinite(R).all()or np.any(R<=0):raise Refused('numeric positive perspective proposal unresolved')
            v=float(np.dot(count,np.log(R)))
            if not isfinite(v):raise Refused('numeric aggregate proposal unresolved')
            return d,R,v
        while perf_counter()<end and W.cap-W.n>=cost+grad_work:
            W.charge(cost,kind='vectorized actual joint numerical EM proposal');d,R,value=evaluate(a,w);it+=1
            if value>best_value:best_value=value;best=(a,w.copy())
            h=count/R;gate=float(np.dot(h,empty-1));G=np.zeros((C,K+1))
            if M:
                G[:,0]=np.bincount(ci,weights=h[fi]*coef,minlength=C)
                G+=np.bincount(slot,weights=h[fi]*lit,minlength=C*(K+1)).reshape(C,K+1)
            v=max(0.,gate+(float(G.max(axis=1).sum())if C else 0.));dot=a*(gate+float((G*w).sum()))
            gap=max(0.,v-dot)/log(2.);stats['numeric_tangent_gap_bits']=gap
            # One physical byte is a proposal-resolution criterion,
            # exact directed tangent below is the sole exclusion.
            if gap<=8.:break
            key=(int(round(a*D)),np.rint(w*D).astype(np.int64).tobytes())
            if key in seen:
                # EM can converge near a simplex boundary slowly.
                # Exact convex polytope FW direction, numeric scalar
                # bisection only as alternative proposal.
                dest=1. if gate+(float(G.max(axis=1).sum())if C else 0.)>0 else 0.
                V=np.zeros_like(w)
                if C:V[np.arange(C),np.argmax(G,axis=1)]=1.
                z=a*w;Z=dest*V
                if dest==1:
                    d1=empty.copy()
                    if M:d1+=np.bincount(fi,weights=coef*V[ci,0]+lit*V[ci,yi],minlength=N)
                    R0=d1
                else:R0=np.ones(N)
                D0=R0-R;l=0.;r=1.
                # Actual source rounding resolution D, not arbitrary
                # decimal tolerance. Protect strictly positive mix.
                while (r-l)*D>1.:
                    x=(l+r)/2.;den=R+x*D0
                    val=float(np.dot(count,D0/den))
                    if val>0:l=x
                    else:r=x
                x=(l+r)/2.;an=(1-x)*a+x*dest
                if not 0<an<1:break
                wn=((1-x)*z+x*Z)/an
                key2=(int(round(an*D)),np.rint(wn*D).astype(np.int64).tobytes())
                if key2 in seen:break
                a=an;w=wn;stats['numeric_FW_steps']+=1;continue
            A.add(1+len(key[1]));seen.add(key)
            # Complete proper latent responsibilities. Empty proposal
            # uses actual original-old fallback; every class M-step
            # pools ALL actual uses. Exact likelihood affine perspective.
            an=float(np.dot(count,a*d/R)/nn)
            if not isfinite(an):raise Refused('numeric gate responsibility unresolved')
            if an<=0.:break
            if an>=1.:an=float(np.nextafter(1.,0.))
            H=a*w*G;den=H.sum(axis=1)
            if C:
                z=den>0;wn=w.copy();wn[z]=H[z]/den[z,None]
            else:wn=w
            if an==a and np.array_equal(wn,w):break
            a=an;w=wn
        stats['iterations']=it
    except (Refused,WorkRefused,MemoryError,OverflowError,ValueError,FloatingPointError)as e:reason=str(e)
    finally:A.close()
    if best is None:return Result(P,p0,g0,(),dict(stats,route='exact neutral fallback',reason=reason))
    a,w=best;Q=[]
    # Actual log rounding regret scale, plus smaller physical ULEB
    # ticket plateaus. Exact profile/CP price decides use.
    S0={D};k=127
    while k<D:S0.add(k);k=128*(k+1)-1
    for n in sorted(S0):
        try:Q.append(rational_point(P,a,w,n))
        except (Refused,ValueError):continue
    if not Q:return Result(P,p0,g0,(),dict(stats,route='exact neutral fallback',reason=reason))
    p=Q[-1]
    try:g=grad(p)
    except (Refused,WorkRefused,MemoryError)as e:return Result(P,p0,g0,(),dict(stats,route='exact neutral fallback',reason=str(e)))
    # Both certified full-source tangents are valid. Preserve the
    # tighter one; actual low-bit proposals remain available.
    if g0.upper<g.upper:p=p0;g=g0
    return Result(P,p,g,tuple(Q),dict(stats,route='numeric EM proposal + exact perspective tangent',reason=reason,seconds=perf_counter()-t))


@dataclass(frozen=True)
class Priced:
    point:object
    cp:bytes
    score:dict
    paid:tuple


@dataclass(frozen=True)
class SparseTrial:
    owner:object
    epoch:int
    point:object
    raw:tuple
    changed:tuple


class SparseRows:
    """One actual fixed-rate score chart; a tied class row deletion only
    touches frames incident to that class. Exact rational numerator
    coefficients, not cancellation of correlated probability boxes.
    Use identical endpoints/tick accounting as Panel.score.
    """
    def __init__(self,P,point):
        from collections import defaultdict
        self.P=P;self.p=P.point(point.rate,point.rows);self.A=Arena(P.L)
        if not 0<self.p.rate<1:raise ValueError('actual strict fixed gate')
        self.post=defaultdict(list);self.coeff=[];self.ticks=[];self.raw=((0,0),)*3;self.epoch=0
        try:
            for i,f in enumerate(P.rows):
                a=b=F(0)
                for c,h in f.classes:
                    w=self.p.row(c,P.K);a+=h*w[0];b+=h*w[f.target+1]
                    if c in self.p.D:self.A.add(2);self.post[c].append((i,h))
                P.W.charge(1+len(f.classes),kind='actual fixed-rate sparse score chart');self.A.add(9)
                t=self.frame(i,a,b);self.coeff.append((a,b));self.ticks.append(t)
                self.raw=tuple((v[0]+z[0],v[1]+z[1])for v,z in zip(self.raw,t))
        except BaseException:self.close();raise
    def close(self):
        self.post.clear();self.coeff.clear();self.ticks.clear();self.A.close()
    def frame(self,i,a,b):
        from predictive_state_operations import ticks
        P=self.P;f=P.rows[i];t=self.p.rate
        if not f.n:z,q=P.ratio(f,self.p)
        else:
            h=sum(v for c,v in f.classes);d=f.current;B=f.old_answer
            if min(a,b)<0 or a+b>t*h:raise ValueError('actual proper sparse perspective coefficients')
            z=(1-t+(a+b/B[1])/(f.n*d[1]),1-t+(a+b/B[0])/(f.n*d[0]))
            q=(1-t+t*F(h,f.n)/d[1],1-t+t*F(h,f.n)/d[0])
        if z[0]<=0 or q[0]<=0:raise Refused('actual positive fixed reserve')
        return tuple((f.count*ticks(x[0],P.bits)[0],f.count*ticks(x[1],P.bits)[1])for x in(z,q,(z[0]/q[1],z[1]/q[0])))
    def trial(self,keys):
        from collections import defaultdict
        P=self.P;K=frozenset(keys)
        if not K<=set(self.p.D):raise ValueError('actual nonneutral row death')
        A=Arena(P.L);D=defaultdict(lambda:[F(0),F(0)]);raw=[list(z)for z in self.raw];T=[]
        try:
            for c in K:
                w=self.p.D[c]
                for i,h in self.post[c]:
                    if i not in D:A.add(3)
                    D[i][0]+=h*(self.p.rate-w[0]);D[i][1]-=h*w[P.rows[i].target+1]
                    P.W.charge(1,kind='actual tied sparse row death')
            for i,(x,y) in D.items():
                a,b=self.coeff[i];a+=x;b+=y;t=self.frame(i,a,b)
                for j,z in enumerate(t):raw[j][0]+=z[0]-self.ticks[i][j][0];raw[j][1]+=z[1]-self.ticks[i][j][1]
                A.add(9);T.append((i,a,b,t))
            q=P.point(self.p.rate,((c,w)for c,w in self.p.rows if c not in K))
            return SparseTrial(self,self.epoch,q,tuple(map(tuple,raw)),tuple(T))
        finally:A.close()
    def commit(self,T):
        if T.owner is not self or T.epoch!=self.epoch:raise ValueError('actual immutable fixed-rate source epoch')
        q,r,C=T.point,T.raw,T.changed
        if q.rate!=self.p.rate or not set(q.D)<=set(self.p.D):raise ValueError('actual fixed-rate death commit')
        for i,a,b,t in C:self.coeff[i]=(a,b);self.ticks[i]=t
        for c in set(self.p.D)-set(q.D):self.post.pop(c,None)
        self.p=q;self.raw=r;self.epoch+=1


def sparse_offers(P,point,build,old_bytes,*,fee_floor=0,physical=None,seconds=None):
    """Finite physical sparse proposal route at one actual rational
    gate. Price every one-row and equal-law whole-bank death, plus all
    rows neutral (same input). Iterate only strict witnessed paid-lower
    ascent. This is NOT an all-subset or all-rate exclusion. Returns
    actual priced offers; independent replay of any accepted CP required.
    A refusal preserves completed proposals and the caller's tangent.
    """
    if type(old_bytes)is not int or old_bytes<0 or seconds is not None and (not isfinite(seconds)or seconds<=0):raise ValueError('actual price/time scope')
    R=[];seen=set();A=Arena(P.L);T=None;reason=None;end=P.W.end if seconds is None else min(P.W.end,perf_counter()+seconds);stats=Counter()
    def price(p,raw):
        if p in seen:return None
        A.add(1+sum(1+len(c)+len(w)for c,w in p.rows));seen.add(p)
        try:cp=build(p)
        except (Refused,WorkRefused):return None
        if type(cp)is not bytes:raise ValueError('actual complete physical CP')
        if physical is not None and len(cp)>physical:return None
        fee=8*(len(cp)-old_bytes)*P.S
        if fee<fee_floor:raise ValueError('unsafe actual active full CP fee floor')
        D=dict(zip(('joint','query','answer'),raw));q=Priced(p,cp,D,(raw[0][0]-fee,raw[0][1]-fee))
        A.add(1+len(cp));R.append(q);stats['priced']+=1;return q
    try:
        T=SparseRows(P,point);inc=price(T.p,T.raw)
        while T.p.rows and perf_counter()<end:
            K=tuple(T.p.D);groups={}
            for c,w in T.p.rows:groups.setdefault(w,set()).add(c)
            menus={frozenset((c,))for c in K}|{frozenset(v)for v in groups.values()}|{frozenset(K)}
            best=None;B=None
            for Z in sorted(menus,key=lambda v:(len(v),tuple(sorted(v)))):
                if perf_counter()>=end:break
                J=T.trial(Z);q=price(J.point,J.raw);stats['deaths']+=1
                if q is not None and (inc is None or q.paid[0]>inc.paid[0])and (best is None or q.paid[0]>best.paid[0]):best=q;B=J
            if best is None:break
            T.commit(B);inc=best;stats['descents']+=1
    except (Refused,WorkRefused,MemoryError)as e:reason=str(e)
    finally:
        if T is not None:T.close()
        A.close()
    return tuple(sorted(R,key=lambda r:(-r.paid[0],len(r.cp),r.cp))),dict(stats,reason=reason,scope='finite fixed-rate sparse deletion proposals')
