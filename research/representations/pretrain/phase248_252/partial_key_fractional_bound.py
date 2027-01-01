"""Partial equivalence upper for complete actual separable donor charts.

Every original witness is retained by a shared class map iff ALL its
physical feature cells have the same class. Distinct witness rows remain
distinct, inverse-map hit blocks are disjoint (owner contract). Unknown
equivalence completion is relaxed to independent inclusion of each
eligible Cartesian cell-tuple block. This is NOT a fitted key map or
an all-renderer bound. Forbid only proven must/cannot-link constraints.
No raw IO. Exact rational arithmetic and cooperative named resource cap.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from heapq import heappush,heappop
from types import MappingProxyType
from joint_latent_parse import Refused
from latent_rule_provenance import Arena

def q(x,L):
    x=F(x)
    if L.bits is not None and max(x.numerator.bit_length(),x.denominator.bit_length())>L.bits:
        raise Refused("class relaxation rational width")
    return x

def z(x,L):
    if L.bits is not None and x.bit_length()>L.bits:raise Refused("class relaxation count width")
    return x

def prod(X,L):
    n=1
    for x in X:L.charge();n=z(n*x,L)
    return n

def add_counts(a,b,L):
    L.charge(len(a))
    return tuple(z(x+y,L)for x,y in zip(a,b))

class Partial:
    """Immutable caller-proved constraints on actual same typed key cells.
    Mapping gives a full MUST-link class for listed cells. Others are
    independent singleton classes (not required distinct). Forbidden
    pairs forbid equality across the actual must classes. No pruning
    on merely observed differences of raw bytes or distinct roles."""
    def __init__(self,groups=(),forbidden=()):
        self.map=MappingProxyType(dict(groups))
        self.adj={}
        for a,b in forbidden:
            a=self.root(a);b=self.root(b)
            if a==b:raise ValueError("inconsistent actual partial identity constraints")
            self.adj.setdefault(a,set()).add(b)
            self.adj.setdefault(b,set()).add(a)
        self.adj=MappingProxyType({a:frozenset(B)for a,B in self.adj.items()})
    def root(self,c):
        return (1,self.map[c])if c in self.map else(0,c)
    def conflict(self,a,b):
        return b in self.adj.get(a,())

@dataclass(frozen=True)
class BoxBound:
    lo:F
    hi:F
    weight:int # named retained row-reference/count payload, excluding shared source

@dataclass(frozen=True)
class Probe:
    lo:F
    hi:F
    boxes:int
    splits:int
    reason:object
    @property
    def excludes_above(self):return self.hi<=0
    @property
    def relaxation_above(self):return self.lo>0

class FrameBound:
    """Actual one Panel.Frame; immutable parsed counts and constraints.
    Resource refusal at construction leaves no certified narrower ratio.
    Keep one frame at a time if all-use resident source panel is large."""
    def __init__(self,f,partial,L,*,owner_certified=False):
        if owner_certified is not True or not isinstance(partial,Partial):
            raise ValueError("actual complete independent donor role count chart")
        self.f=f;self.C=partial;self.L=L;self.A=Arena(L)
        self.k=f.k
        if type(f.k)is not int or f.k<1 or len(f.roles)<2:
            raise ValueError("actual disjoint render inverse partition")
        try:
            R=[]
            for T in f.roles:
                D={}
                for c,v in T.items():
                    L.charge(1+len(v));v=tuple(v)
                    if len(v)!=f.k or any(type(x)is not int or x<0 for x in v)or v[0]<=0 or any(x>v[0]for x in v[1:]):
                        raise ValueError("actual complete donor and inverse counts")
                    a=partial.root(c)
                    if a not in D:
                        self.A.add(2+len(v));D[a]=tuple(z(x,L)for x in v)
                    else:D[a]=add_counts(D[a],v,L)
                self.A.add(1+len(D));R.append(tuple(D.items()))
            self.rows=tuple(R)
            self.mN,self.mH=self.mandatory(self.rows)
            self.cap=self.chord_cap(self.rows)
        except BaseException:self.close();raise
    def close(self):self.rows=();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def totals(self,rows):
        L=self.L
        S=[]
        for T in rows:
            v=(0,)*self.k
            for a,w in T:v=add_counts(v,w,L)
            S.append(v)
        n=prod((v[0]for v in S),L)
        h=z(sum(prod((v[j]for v in S),L)for j in range(1,self.k)),L)
        if not 0<=h<=n:raise ValueError("actual disjoint inverse hit mass")
        return n,h
    def mandatory(self,rows):
        L=self.L
        D=tuple(dict(T)for T in rows)
        X=set.intersection(*(set(T)for T in D))
        n=h=0
        for a in X:
            V=tuple(T[a]for T in D)
            n=z(n+prod((v[0]for v in V),L),L)
            h=z(h+sum(prod((v[j]for v in V),L)for j in range(1,self.k)),L)
        if not 0<=h<=n:raise ValueError("actual mandatory inverse partition")
        return n,h
    def fraction_box(self,rows):
        """Bound EACH tuple h_t/n_t in this Cartesian box by products
        of role-wise inverse fractions. No tuple enumeration. Positive
        terms for different inverse assignments may collide only in
        relaxation, so clamp upper1 (actual disjoint inverse contract)."""
        if not all(rows):return F(0),F(0)
        L=self.L;lo=hi=F(0)
        for j in range(1,self.k):
            a=b=F(1)
            for T in rows:
                L.charge(len(T));V=tuple(q(F(v[j],v[0]),L)for _,v in T)
                a=q(a*min(V),L);b=q(b*max(V),L)
            lo=q(lo+a,L);hi=q(hi+b,L)
        if lo>1:raise ValueError("actual disjoint inverse lower")
        return lo,min(F(1),hi)
    def chord_cap(self,rows):
        """Closed-form all-rate hit-ratio upper with NO tuple splits.
        The optional nonmandatory empirical block ratio q_t lies in
        [a,b]; the weighted positive-part is bounded by moving its
        exact mass/mean to endpoints a,b. Thus replace the entire
        optional set by TWO fictitious blocks with positive weights.
        Maximizing the resulting ratio is solved by including neither,
        only the high endpoint, or both. Forbidden tuples are relaxed.
        """
        if not all(rows):return F(0)
        L=self.L;N,H=self.totals(rows);n,h=self.mandatory(rows)
        N-=n;H-=h
        a,b=self.fraction_box(rows);C=[F(h,n)]if n else [F(0)]
        if n+N:C.append(q(F(h+H,n+N),L))
        if N and b>a:
            E=q((H-a*N)/(b-a),L)
            if not 0<=E<=N:raise ArithmeticError("actual weighted ratio endpoint moment")
            if n+E:C.append(q((h+b*E)/(n+E),L))
        return min(b,max(C))

    def no_conflict(self,rows):
        L=self.L;A=tuple(set(a for a,v in T)for T in rows)
        for j,B in enumerate(A):
            for C in A[j+1:]:
                if len(B)>len(C):X,Y=C,B
                else:X,Y=B,C
                for a in X:
                    Z=self.C.adj.get(a,());L.charge(1+min(len(Z),len(Y)))
                    if Z and not Z.isdisjoint(Y):return False
        return True
    def box(self,rows,r):
        """Enclose sum over OPTIONAL, NONFORBIDDEN tuples of
        max(0,H_t-r N_t). Remove mandatory terms exactly before the
        convex chord. A conflicting box may relax all remaining blocks."""
        L=self.L;cells=1+len(rows)+sum(len(T)for T in rows)
        if not all(rows):return BoxBound(F(0),F(0),cells)
        N,H=self.totals(rows);n,h=self.mandatory(rows);N-=n;H-=h
        if not 0<=H<=N:raise ValueError("actual optional inverse partition")
        if not N:return BoxBound(F(0),F(0),cells)
        a,b=self.fraction_box(rows)
        if b<=r:return BoxBound(F(0),F(0),cells)
        # Weighted mean of all nonmandatory blocks inside same per-tuple
        # interval. Remove exact mandatory counts first; forbidden blocks
        # can only increase the nonnegative relaxation numerator.
        h0=q(max(F(0),H-r*N),L)
        if a>=r:U=q(H-r*N,L)
        elif a==b:U=q(N*max(F(0),a-r),L)
        else:
            # Convex positive-part chord above x->max(0,x-r).
            U=q((b-r)*(H-a*N)/(b-a),L)
        if not 0<=h0<=U:raise ArithmeticError("actual positive-part chord")
        good=self.no_conflict(rows)
        if all(len(T)==1 for T in rows)and not good:return BoxBound(F(0),F(0),cells)
        return BoxBound(h0 if good else F(0),U,cells)
    def probe(self,r):
        """Return rigorous optional-block fractional sign interval even
        on a cooperative named refusal during refinement. If upper<=0,
        every admissible NONEMPTY true join has hit ratio<=r. If lower>0
        only the independent optional-block RELAXATION can exceed r.
        Do not treat relaxation witness as an actual shared class map."""
        r=q(r,self.L)
        if not 0<=r<=1:raise ValueError("actual hit-rate probe")
        L=self.L;A=Arena(L);heap=[];seq=0;ns=0;reason=None
        b=q(self.mH-r*self.mN,L)
        # Even initial construction refused: universal positive-part
        # <=H_all (possibly expensive); caller retains previous r cap.
        try:
            x=self.box(self.rows,r);lo=q(b+x.lo,L);hi=q(b+x.hi,L)
            if x.hi>x.lo:
                A.add(x.weight);heappush(heap,(-(x.hi-x.lo),seq,self.rows,x));seq+=1
            while lo<=0<hi and heap:
                # Keep parent receipt until BOTH exact child receipts and
                # named scratch are admitted. Refusal retains old interval.
                _,_,T,P=heap[0]
                j=max(range(len(T)),key=lambda k:len(T[k]))
                if len(T[j])<=1:raise AssertionError("exact singleton should close")
                m=len(T[j])//2
                U=T[:j]+(T[j][:m],)+T[j+1:]
                V=T[:j]+(T[j][m:],)+T[j+1:]
                B=Arena(L)
                try:
                    B.add(2+2*len(T)+len(T[j]))
                    C=self.box(U,r);D=self.box(V,r)
                    l=q(lo-P.lo+C.lo+D.lo,L);h=q(hi-P.hi+C.hi+D.hi,L)
                    # Child chord enclosures are positive but their sum
                    # may be looser due to independent factor ranges.
                    # Do not clamp the maintained sum (would break later
                    # replacement ledger); external min is separate.
                    need=sum(X.weight for X in(C,D)if X.hi>X.lo)
                    A.add(need)
                finally:B.close()
                heappop(heap);A.drop(P.weight)
                for Q,X in ((U,C),(V,D)):
                    if X.hi>X.lo:heappush(heap,(-(X.hi-X.lo),seq,Q,X));seq+=1
                lo,hi=l,h;ns+=1
            return Probe(lo,hi,len(heap),ns,None)
        except Refused as e:
            # The parent remains represented if any child failed before
            # the commit. If no initial complete box, propagate refusal.
            if 'lo' not in locals():raise
            return Probe(lo,hi,len(heap),ns,str(e))
        finally:A.close()
    def upper(self,resolution):
        """Caller derives desired positive ratio resolution from actual
        decision or log/tariff budget. No hard-coded search depth.
        A refused/ambiguous probe retains last proved upper. Always
        range [0,1]. Return also mandatory denominator and receipts."""
        e=q(resolution,self.L)
        if e<=0:raise ValueError("actual positive decision resolution")
        a=F(0);b=self.cap;calls=0;reason=None
        try:
            while b-a>e:
                r=q((a+b)/2,self.L);P=self.probe(r);calls+=1
                if P.excludes_above:b=r
                elif P.relaxation_above:a=r
                else:reason=P.reason or "undecided relaxation probe";break
                if P.reason is not None:reason=P.reason;break
        except Refused as E:reason=str(E)
        return dict(hit_ratio_upper=b,relaxation_lower=a,mandatory=self.mN,calls=calls,reason=reason)
    def expert_ratio_upper(self,U,hit_relative,empty_relative,invalid_relative=0):
        """General proper hit/invalid/empty law. hit_relative is actual
        upper target likelihood ratio per hit (may include perfect
        conditional answer oracle); invalid_relative from declared
        old fallback, 0 when all rendered bindings valid. Empty branch
        excluded only when mandatory denominator positive.
        """
        L=self.L;U=q(U,L);h=q(hit_relative,L);e=q(empty_relative,L);v=q(invalid_relative,L)
        if not 0<=U<=1 or min(h,e,v)<0:raise ValueError("actual positive expert target-ratio bounds")
        # Invalid fraction <=1-hit. Handle even h<v monotonically.
        r=q(v+U*max(F(0),h-v),L)
        return r if self.mN else max(r,e)

    def relative_upper(self,U,*,fallback="current",invalid_fallback=None,alpha=None):
        """Actual positive current target directed interval. Empty
        candidate join can use actual old/current fallback iff not
        ruled out by mandatory block. Free common outer rate enlarged
        to per-frame rate. Fixed alpha gives stronger matching bound."""
        if fallback not in("current","original")or invalid_fallback not in(None,"current","original"):raise ValueError("actual declared empty/invalid join law")
        p=tuple(map(F,self.f.current));b=tuple(map(F,self.f.old))
        if len(p)!=2 or len(b)!=2 or not 0<p[0]<=p[1]<=1 or not 0<b[0]<=b[1]<=1:
            raise ValueError("actual old mass intervals")
        U=q(U,self.L)
        if not 0<=U<=1:raise ValueError("actual nonempty hit upper")
        # Invalid rendered bindings are disjoint from actual hits;
        # upper their mass by 1-hit. None requires owner-certified
        # EVERY generated binding valid (complete whole query or legal
        # first-delimiter/STOP rendering/pushforward).
        if invalid_fallback=="current":r=q(1+U*(1/p[0]-1),self.L)
        elif invalid_fallback=="original":r=q((U+(1-U)*b[1])/p[0],self.L)
        else:r=q(U/p[0],self.L)
        if not self.mN:r=max(r,q(b[1]/p[0],self.L)if fallback=="original"else F(1))
        if alpha is None:return max(F(1),r)
        a=q(alpha,self.L)
        if not 0<=a<1:raise ValueError("actual positive reserve rate")
        return q(1-a+a*r,self.L)

def panel_ratio_uppers(P,partial=None,*,fallback="current",invalid_fallback=None,
                       resolution=None,owner_certified=False):
    """Stream exact optimistic nonempty hit/old-relative ratios for a
    complete actual Panel, including mandatory same-cell equality.
    Retain all ratios only if caller's named capacity permits it.
    At an unknown resource refusal the prefix is NOT a whole score;
    caller must discard or fill every remaining event with safe upper.
    resolution=None uses closed-form two-endpoint chord, no Cartesian
    branch. The actual global shared gate rate can then be bounded by
    the existing directed concave rate fitter on these ratios, rather
    than a per-frame free-rate relaxation. No latent independent-draw
    assumptions: for any posterior-supported admissible partition,
    mixture of actual per-frame probabilities obeys same point upper.
    """
    if not owner_certified or not P.sealed:
        raise ValueError("actual complete shared feature/provider certificate")
    C=Partial()if partial is None else partial
    for f in P.frames:
        with FrameBound(f,C,P.L,owner_certified=True)as B:
            r=B.cap if resolution is None else B.upper(resolution)["hit_ratio_upper"]
            # Relative expert target upper, NOT max with neutral1
            # except when empty fallback really permits it. Alpha=1
            # is only the algebraic expert endpoint for rate fitting.
            p=tuple(map(F,f.current));b=tuple(map(F,f.old))
            if len(p)!=2 or len(b)!=2 or not 0<p[0]<=p[1]<=1 or not 0<b[0]<=b[1]<=1:
                raise ValueError("actual same old complete target mass intervals")
            if invalid_fallback=="current":u=q(1+r*(1/p[0]-1),P.L)
            elif invalid_fallback=="original":u=q((r+(1-r)*b[1])/p[0],P.L)
            elif invalid_fallback is None:u=q(r/p[0],P.L)
            else:raise ValueError("actual invalid render law")
            if fallback not in("current","original"):raise ValueError("actual empty law")
            if not B.mN:u=max(u,F(1)if fallback=="current"else q(b[1]/p[0],P.L))
            yield f.count,u,B.mN,r

def panel_joint_uppers(P,answer_intervals,partial=None,*,fallback="original",
                       invalid_fallback=None,resolution=None,owner_certified=False):
    """Perfect new conditional answer relaxation on each nonempty
    rendered query hit; SAME actual old conditional answer on empty
    and invalid fallback branches. Actual common outer gate rate still
    shared; do NOT clamp each event with neutral1 before that fit.
    Yield complete (count,expert_relative_U,mandatory_N,hit_U).
    All admissible shared class maps (and posterior mixtures thereof)
    obey this upper for the declared recipe/provider/render family.
    """
    if not owner_certified or not P.sealed:
        raise ValueError("actual complete joint source/provider/empty-answer certificate")
    if fallback not in("original","current")or invalid_fallback not in(None,"original","current"):
        raise ValueError("actual fixed fallback law")
    A=tuple(answer_intervals)
    if len(A)!=len(P.frames):raise ValueError("actual complete aligned old conditional answer extent")
    C=Partial()if partial is None else partial
    for f,ba in zip(P.frames,A):
        p=tuple(map(F,f.current));b=tuple(map(F,f.old));ba=tuple(map(F,ba))
        if any(len(v)!=2 or not 0<v[0]<=v[1]<=1 for v in(p,b,ba)):
            raise ValueError("actual old query and conditional answer mass intervals")
        with FrameBound(f,C,P.L,owner_certified=True)as B:
            U=B.cap if resolution is None else B.upper(resolution)["hit_ratio_upper"]
            hit=q(1/(p[0]*ba[0]),P.L)
            empty=F(1)if fallback=="current"else q(b[1]/p[0],P.L)
            invalid=F(0)if invalid_fallback is None else F(1)if invalid_fallback=="current"else q(b[1]/p[0],P.L)
            yield f.count,B.expert_ratio_upper(U,hit,empty,invalid),B.mN,U

