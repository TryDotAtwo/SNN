"""Native integer/source quotient for actual causal clock acquisition.

One actual prior physical occurrence can belong to several fixed
recipe banks (rooted/detached etc). Keep one interval and its actual
recipe-membership mask. For current normalized target counts N_j,H_j,
all shared coordinate residuals combine BEFORE division by the SAME
complete accepted B:
 d_occ=(h*A_mask-z*C_mask)/B,
 A=sum_j alpha_j/N_j, C=sum_j alpha_j H_j/N_j^2.
Group these rational coefficients by actual membership mask once per
event; arbitrary integer renderer counts use common denominator and
signed integer directed tick floors, no Fraction per occurrence/type.
Only read actual dense causal prefix coordinates which can flip a paid
guard. Zero-hit recipe has invariant target mass under any positive
score, no loss response. General fractional donor rows fallback to the
same previous Catalog on complete actual count vectors.

The immutable before-birth prefix vector is owned by source event
provider; current old clock distance already known, no O(types) copy
or computation for every prior donor unless a candidate needs it.
No raw loader, no new source execution. Full exact selected point and
physical code replay remain authority.
"""
from fractions import Fraction as F
from math import gcd
from collections import defaultdict
from learned_causal_clock import Catalog,Donor,Clock,Score,edit_intervals
from latent_rule_provenance import Arena
from joint_latent_parse import Refused


def integer_mass(x):
    if type(x)is int:return x
    if isinstance(x,F)and x.denominator==1:return x.numerator
    return None


def _layout(types,clock):
    T=tuple(types)
    if any(type(e)is not int or e<0 for e in T)or len(set(T))!=len(T):raise ValueError('actual unique physical event-type prefix coordinates')
    return T,tuple(clock.get(e)for e in T)


def _exact_counts(T,P,Q):
    if len(Q)!=len(P)or any(q<0 or p<q for p,q in zip(P,Q)):raise ValueError('actual before-birth prefix within current reset extent')
    return tuple(sorted((e,p-q)for e,p,q in zip(T,P,Q)if p!=q))


def _row(R,K,P):
    """Actual (old distance, all mass, hit mass, before-birth prefix,
    physical recipe membership bitmask). Provider certifies distance
    from decoded old clock and complete actual occurrence uniqueness.
    """
    if type(R)is not tuple or len(R)!=5:raise ValueError('actual immutable physical interval record')
    d,z,h,Q,m=R
    if type(d)is not int or d<0 or type(Q)is not tuple or len(Q)!=K or type(m)is not int or m<=0 or type(z)is not int and not isinstance(z,F)or type(h)is not int and not isinstance(h,F)or not 0<=h<=z:raise ValueError('actual complete causal interval record')
    return d,z,h,Q,m


def _groups(m):
    while m:
        q=m&-m;yield q.bit_length()-1;m-=q


class FastCatalog(Catalog):
    def __init__(self,clock,score,weights,graph_limits,arithmetic_limits,W,bits,*,types,source_token,old_token,owner_certified=False,distinct_interval_classes=False,compute_upper=False):
        super().__init__(clock,score,weights,graph_limits,arithmetic_limits,W,bits,source_token=source_token,old_token=old_token,owner_certified=owner_certified)
        if type(distinct_interval_classes)is not bool or type(compute_upper)is not bool:raise ValueError('actual per-recipe distinct interval count-vector receipt/upper policy')
        self.types,self.increments=_layout(types,clock);self.distinct_interval_classes=distinct_interval_classes;self.fast_events=self.fallback_events=0;self.physical_occurrences=0;self.mask_uses=0;self.compute_upper=compute_upper;self.fast_bit_upper=0
    def add_intervals(self,B,prefix,intervals,*,owner_certified=False):
        if not self.valid or self.sealed or owner_certified is not True or type(prefix)is not tuple or len(prefix)!=len(self.types)or type(intervals)is not tuple or any(type(x)is not int or x<0 for x in prefix):raise ValueError('actual complete causal clock prefix/interval source receipt')
        H=Arena(self.G)
        try:
            H.add(8*len(intervals)+4*len(prefix)+8*len(self.weights))
            if self._fast(B,prefix,intervals):self.fast_events+=1;return
            # Actual general rational-donor fallback; reconstruct exact
            # interval vectors only now. No partial fast mutation.
            R=[[]for _ in self.weights]
            for row in intervals:
                d,z,h,Q,m=_row(row,len(prefix),prefix);A=_exact_counts(self.types,prefix,Q)
                if self.clock.distance(A)!=d or m>>len(R):raise ValueError('actual same decoded old interval distance/recipe extent')
                t=Donor(A,z,h)
                for j in _groups(m):R[j].append(t)
            super().add(B,tuple(map(tuple,R)));self.fallback_events+=1;self.physical_occurrences+=len(intervals)
        except BaseException:self.close();raise
        finally:H.close()
    def _fast(self,B,P,R):
        L=self.L;W=self.W;G=self.G;K=len(self.weights);B=L.pair(B);n=[0]*K;h=[0]*K;bestn=[0]*K;besth=[0]*K;M=0;D=[];g=self.score.guards;mag=1;wg=1
        # Admit INTEGER input before mutating source accumulation.
        for row in R:
            d,z,v,Q,m=_row(row,len(P),P)
            if m>>K:raise ValueError('actual complete recipe membership mask')
            a,b=integer_mass(z),integer_mass(v)
            if a is None or b is None:return False
            L.ck(a);L.ck(b);w=self.score.weight(d);L.ck(w);mag=max(mag,a.bit_length());wg=max(wg,w.bit_length());D.append((d,a,b,Q,m,w));M+=m.bit_count()
        # All actual weighted normalizers/hits in ONE occurrence pass.
        # Nonzero target class upper uses actual occurrence hit ratio;
        # count-vector distinct owner => exact class relaxation, otherwise
        # individual occurrence relaxation is safely looser.
        bound=mag+wg+max(1,len(D).bit_length())
        direct=bound<=L.bits
        if direct:self.fast_bit_upper=max(self.fast_bit_upper,bound)
        for d,z,v,Q,m,w in D:
            if not z:continue
            a,b=(w*z,w*v)if direct else(L.mul(w,z),L.mul(w,v))
            for j in _groups(m):
                if direct:n[j]+=a;h[j]+=b
                else:n[j]=L.add(n[j],a);h[j]=L.add(h[j],b)
                if self.compute_upper:
                    cmp=v*bestn[j]>besth[j]*z if 2*mag<=L.bits else L.mul(v,bestn[j])>L.mul(besth[j],z)
                    if not bestn[j]or cmp:bestn[j]=z;besth[j]=v
        for x in (*n,*h):L.ck(x)
        base=delta=F(0);A=[None]*K;C=[None]*K;live=0
        for j,(a,b,p)in enumerate(zip(n,h,self.weights)):
            if not a or not p:continue
            q=L.qdiv(b,a);base=L.qadd(base,L.qmul(p,q))
            if self.compute_upper:
                u=L.qdiv(besth[j],bestn[j]);delta=L.qadd(delta,L.qmul(p,L.qsub(u,q)))
            if b:
                A[j]=L.qdiv(p,a);C[j]=L.qdiv(L.qmul(p,b),L.mul(a,a));live|=1<<j
        if base>=B[1]or delta<0:raise ValueError('actual complete accepted old positional score/occurrence normalization')
        U=L.log(L.qadd(1,L.qdiv(delta,B[0])))[1]if self.compute_upper else 0
        # Only hit-bearing actual recipe memberships may affect the
        # observed target; all-zero hit rows invariant for every clock.
        # Per mask/bonus compute the common rational integer coefficient
        # ONCE, including S and shared directed B endpoints.
        cache={};cols=tuple((i,e,c,P[i])for i,(e,c)in enumerate(zip(self.types,self.increments))if P[i]);single=len(g)==1 and g[0][0].op==1
        def coeff(mask):
            V=cache.get(mask)
            if V is not None:return V
            x=L.qsum(A[j]for j in _groups(mask));y=L.qsum(C[j]for j in _groups(mask));den=L.mul(x.denominator//gcd(x.denominator,y.denominator),y.denominator);a=L.mul(x.numerator,den//x.denominator);c=L.mul(y.numerator,den//y.denominator)
            l=L.qdiv(L.rat(self.S,den),B[1]);u=L.qdiv(L.rat(self.S,den),B[0]);D={}
            for q,v in g:D[v]=(L.qmul(l,v),L.qmul(u,v))
            rb=mag+max(a.bit_length(),c.bit_length())+1;tb=rb+max((max(l.numerator.bit_length(),u.numerator.bit_length())for l,u in D.values()),default=0);wide=tb<=L.bits
            if wide:self.fast_bit_upper=max(self.fast_bit_upper,tb)
            V=(a,c,D,wide);cache[mask]=V;return V
        def box(x,v,wide):
            l,u=v if x>=0 else(v[1],v[0]);a,b=(x*l.numerator,x*u.numerator)if wide else(L.mul(x,l.numerator),L.mul(x,u.numerator));return a//l.denominator,-((-b)//u.denominator)
        # Before publishing persistent deltas, actual event row source
        # record/work admission. Resource refusal fail-stops Catalog.
        W.charge(1+len(R)+M,kind='actual combined prior interval/recipe counts');G.charge(1+len(R))
        can=sum(bool(m&live)and bool(z)for d,z,v,Q,m,w in D)*len(cols)*max(1,len(g));W.charge(can,kind='actual conservative shared clock interval visits');G.charge(can)
        for d,z,v,Q,m,w in D:
            m&=live
            if not m or not z:continue
            a,c,V,wide=coeff(m);r=v*a-z*c if wide else L.sub(L.mul(v,a),L.mul(z,c))
            # Shared donor has one signed coefficient across all actual
            # recipe banks. No duplicate rounded mass or target-hit.
            if single:
                guard,b=g[0];T=guard.threshold
                x,y=box(r,V[b],wide);f,k=box(-r,V[b],wide);old=d<=T
                for i,e,c,p in cols:
                    # For an old-unselected donor, no integer t>=0 can
                    # bring it into <=T if even deleting EVERY observed
                    # increment of this type is insufficient.
                    if not old and c*p<d-T:continue
                    q=Q[i];n0=p-q
                    if type(q)is not int or q<0 or n0<0:raise ValueError('actual causally earlier prefix coordinate')
                    if not n0:continue
                    t=c+(T-d)//n0
                    if old:
                        self._diff(e,t+1,f,k,1);self.terms+=1
                    elif t>=0:
                        self._diff(e,0,x,y,1);self._diff(e,t+1,-x,-y,-1);self.terms+=1
            else:
                for i,e,c,p in cols:
                    q=Q[i];n0=p-q
                    if type(q)is not int or q<0 or n0<0:raise ValueError('actual causally earlier prefix coordinate')
                    if not n0:continue
                    for guard,b in g:
                        for a,t,k in edit_intervals(guard,d,c,n0):
                            x,y=box(k*r,V[b],wide);self._diff(e,a,x,y,1)
                            if t is not None:self._diff(e,t+1,-x,-y,-1)
                            self.terms+=1
        self.events+=1;self.occurrences+=M;self.physical_occurrences+=len(R);self.active+=sum(bool(x)for x in n);self.hit+=sum(bool(x)for x in h);self.raw_upper+=U;self.mask_uses+=len(cache)
        return True
    def geometry(self):
        d=super().geometry();d.update(fast_events=self.fast_events,fallback_events=self.fallback_events,physical_occurrences=self.physical_occurrences,actual_membership_masks=self.mask_uses,fast_operand_bit_upper=self.fast_bit_upper,all_clock_bound_scope='exact count-vector class hull on certified distinct rows; safe individual occurrence hull otherwise'if self.compute_upper else 'not computed');
        if not self.compute_upper:d['all_additive_clock_raw_upper']=None
        return d
    def shortlist(self,price):
        d=super().shortlist(price)
        if not self.compute_upper:d['all_clock_raw_upper']=None
        return d


def _fractional_point(B,prefix,intervals,types,weights,score,old_clock,new_clock,L,*,owner_certified=False):
    """Exact finite same accepted old law, only CHANGED physical type
    prefix coordinates read per donor. Integer/Fraction masses general.
    Caller owns complete immutable source interval receipt/old scores.
    """
    if owner_certified is not True or type(prefix)is not tuple or type(intervals)is not tuple:raise ValueError('actual complete selected clock point source')
    T,c=_layout(types,old_clock);d=tuple((i,new_clock.get(e)-z)for i,(e,z)in enumerate(zip(T,c))if new_clock.get(e)!=z);w=tuple(map(F,weights));K=len(w)
    if len(prefix)!=len(T)or not w or min(w)<0 or not sum(w)<1:raise ValueError('actual fixed positive accepted recipe weights')
    N=[F(0)]*K;H=N.copy();U=N.copy();V=N.copy();B=L.pair(B)
    for R in intervals:
        a,z,h,Q,m=_row(R,len(prefix),prefix)
        if m>>K:raise ValueError('actual recipe membership extent')
        b=a
        for i,q in d:
            if not 0<=Q[i]<=prefix[i]:raise ValueError('actual before-birth prefix')
            b=L.add(b,L.mul(q,prefix[i]-Q[i]))
        if b<0:raise ValueError('actual nonnegative learned relative position')
        x=score.weight(a);y=score.weight(b);n=L.qmul(x,z);h0=L.qmul(x,h);q=L.qmul(y,z);h1=L.qmul(y,h)
        for k in _groups(m):N[k]=L.qadd(N[k],n);H[k]=L.qadd(H[k],h0);U[k]=L.qadd(U[k],q);V[k]=L.qadd(V[k],h1)
    D=base=F(0)
    for p,n,h,u,v in zip(w,N,H,U,V):
        if bool(n)!=bool(u):raise ArithmeticError('actual positive score reserve keeps recipe support')
        if n:
            r=L.qdiv(h,n);base=L.qadd(base,L.qmul(p,r));D=L.qadd(D,L.qmul(p,L.qsub(L.qdiv(v,u),r)))
    if base>=B[1]:raise ValueError('actual complete accepted baseline inconsistent with selected clock point')
    l=L.qadd(1,L.qdiv(D,B[0]if D<0 else B[1]));h=L.qadd(1,L.qdiv(D,B[1]if D<0 else B[0]));return(l,h),tuple(((h,v),(n,u))for h,v,n,u in zip(H,V,N,U))


def point(B,prefix,intervals,types,weights,score,old_clock,new_clock,L,*,owner_certified=False):
    if owner_certified is not True or type(prefix)is not tuple or type(intervals)is not tuple:raise ValueError('actual complete selected clock point source')
    T,c=_layout(types,old_clock);D=tuple((i,new_clock.get(e)-z)for i,(e,z)in enumerate(zip(T,c))if new_clock.get(e)!=z);w=tuple(map(F,weights));K=len(w)
    if len(prefix)!=len(T)or not w or min(w)<0 or not sum(w)<1:raise ValueError('actual fixed positive accepted recipe weights')
    N=[0]*K;H=N.copy();U=N.copy();V=N.copy();B=L.pair(B);L.charge(1+len(intervals)*(1+len(D)),kind='actual exact integer clock point')
    for R in intervals:
        a,z,h,Q,m=_row(R,len(prefix),prefix);z0,h0=integer_mass(z),integer_mass(h)
        if z0 is None or h0 is None:return _fractional_point(B,prefix,intervals,types,weights,score,old_clock,new_clock,L,owner_certified=True)
        if m>>K:raise ValueError('actual recipe membership extent')
        b=a
        for i,q in D:
            if not 0<=Q[i]<=prefix[i]:raise ValueError('actual before-birth prefix')
            b=L.add(b,L.mul(q,prefix[i]-Q[i]))
        if b<0:raise ValueError('actual nonnegative learned relative position')
        x=score.weight(a);y=score.weight(b);n=L.mul(x,z0);h=L.mul(x,h0);q=L.mul(y,z0);v=L.mul(y,h0)
        for j in _groups(m):N[j]=L.add(N[j],n);H[j]=L.add(H[j],h);U[j]=L.add(U[j],q);V[j]=L.add(V[j],v)
    z=base=F(0)
    for p,n,h,u,v in zip(w,N,H,U,V):
        if bool(n)!=bool(u):raise ArithmeticError('actual positive donor reserve activity')
        if n:
            r=L.qdiv(h,n);base=L.qadd(base,L.qmul(p,r));z=L.qadd(z,L.qmul(p,L.qsub(L.qdiv(v,u),r)))
    if base>=B[1]:raise ValueError('actual accepted baseline inconsistent with new clock point')
    l=L.qadd(1,L.qdiv(z,B[0]if z<0 else B[1]));h=L.qadd(1,L.qdiv(z,B[1]if z<0 else B[0]));return(l,h),tuple(((h,v),(n,u))for h,v,n,u in zip(H,V,N,U))
