"""Exact nonnegative rational denominator-lane forward arithmetic.
No persistent Fraction posterior. Common integer arithmetic or fixed-point
comparison; a near tie falls back to the exact signed rational sum.
"""
from math import gcd,lcm
from fractions import Fraction as F
from collections import Counter,defaultdict

def add(dst,n,d=1):
    n=int(n);d=int(d);assert d>0
    if n:dst[d]=dst.get(d,0)+n
def merge(dst,src,n=1,d=1):
    # Same denominator lanes aggregate before division. Reduce static factor,
    # not every lane; integer deterministic and positivity are independent.
    if not n:return
    g=gcd(n,d);n//=g;d//=g
    for e,a in src.items():add(dst,a*n,e*d)
def total(rows):
    z={}
    for r in rows:merge(z,r)
    return {d:n for d,n in z.items() if n}
def diff(a,b,ka=1,kb=1):
    z={d:ka*n for d,n in a.items() if n}
    for d,n in b.items():add(z,-kb*n,d)
    return {d:n for d,n in z.items() if n}
def frac(x):
    # Projection does not need this scalar; exact score consumer may.
    D=lcm(*x) if x else 1
    return F(sum(n*(D//d) for d,n in x.items()),D)
def primitive(x):
    if not x:return {}
    z={}
    for d,n in x.items():
        if not n:continue
        g=gcd(abs(n),d);add(z,n//g,d//g)
    return {d:n for d,n in z.items() if n}

def ints(rows,bits=None):
    """Clear common denominators, refusing a declared width before a too-wide
    denominator product (intermediate gcd/division still charged).
    Returns exact integers and shared denominator without normalizing."""
    ds=set(d for r in rows for d,n in r.items() if n)
    L=1
    for d in sorted(ds):
        k=d//gcd(L,d)
        # L*k has at least bitlen(L)+bitlen(k)-1 bits.
        if bits is not None and L.bit_length()+k.bit_length()-1>bits:return None
        L*=k
        if bits is not None and L.bit_length()>bits:return None
    v=tuple(sum(n*(L//d) for d,n in r.items()) for r in rows)
    return v,L

def height(x):
    """Conservative exponent of sum absolute values: |n/d|<2**(bn-bd+1)."""
    return max((abs(n).bit_length()-d.bit_length()+1 for d,n in x.items() if n),default=0)+max(0,(len(x)-1).bit_length())
def ceildiv(n,d):return -((-n)//d)
def bounds(x,p):
    L=H=0
    for d,n in x.items():
        # Negative n allowed; exact floor/ceil using Euclidean quotient.
        a,b=(n<<p,d) if p>=0 else (n,d<<(-p))
        q,r=divmod(a,b);L+=q;H+=q+bool(r)
    return L,H
def ceil_pos(n,d):assert n>=0 and d>0;return (n+d-1)//d
class Unresolved(Exception):
    """A declared arithmetic payload cap prevents exact comparison/state/score.
    Caller may retry, or explicitly use a different bounded ticket law."""
class Arithmetic:
    def __init__(self,width=128,mode='auto',exact_bits_cap=None):
        assert width>=4 and mode in ('auto','common','lanes')
        assert exact_bits_cap is None or exact_bits_cap>=1
        self.width=width;self.mode=mode;self.cap=exact_bits_cap;self.stat=Counter()
    def common(self,rows,limit,extra_bits=0):
        rows=tuple(rows)
        self.stat['common_attempt']+=1
        # Every nonnegative result <=limit. Multiples/adds in consumer may
        # need extra_bits. Limit is a proved bound, not measured magnitude.
        cap=None if self.mode=='common' else self.width-limit.bit_length()-extra_bits
        if self.cap is not None:
            hard=self.cap-limit.bit_length()-extra_bits;cap=hard if cap is None else min(cap,hard)
        if self.mode=='lanes' or cap is not None and cap<1:return None
        z=ints(rows,cap)
        if z is None:self.stat['common_refused']+=1;return None
        V,L=z
        self.stat['common_success']+=1;self.stat['common_den_bits']=max(self.stat['common_den_bits'],L.bit_length())
        self.stat['common_num_bits']=max(self.stat['common_num_bits'],max(map(int.bit_length,V),default=0))
        return z
    def sign(self,a,b={},ka=1,kb=1):
        v=primitive(diff(a,b,ka,kb))
        self.stat['comparisons']+=1
        if not v:self.stat['exact_cancellation']+=1;return 0
        if all(n>=0 for n in v.values()):return 1
        if all(n<=0 for n in v.values()):return -1
        if (len(v)-1).bit_length()<=self.width-2:
            p=self.width-height(v)-2
            lo,hi=bounds(v,p)
            self.stat['interval_comparisons']+=1
            if lo>0:return 1
            if hi<0:return -1
            if lo==hi==0:return 0
        else:self.stat['interval_refused_lane_count']+=1
        # Cannot certify a near tie, regardless of the rounding mode.
        cap=None if self.cap is None else self.cap-max(0,height(v))
        z=ints((v,),cap)
        if z is None:self.stat['refused_exact_compare']+=1;raise Unresolved('signed sum payload')
        I,D=z;k=I[0]
        self.stat['exact_comparison_fallback']+=1
        self.stat['fallback_den_bits']=max(self.stat['fallback_den_bits'],D.bit_length())
        self.stat['fallback_num_bits']=max(self.stat['fallback_num_bits'],abs(k).bit_length())
        return (k>0)-(k<0)
    def winner(self,rows,limit):
        ids=sorted(rows)
        if len(ids)==1:return ids[0]
        v=tuple(rows[i] for i in ids)
        z=self.common(v,limit)
        if z is not None:return max(zip(ids,z[0]),key=lambda t:(t[1],-t[0]))[0]
        # One positive interval per candidate; contest only potential winners.
        if max((len(r)-1).bit_length() for r in v)<=self.width-2:
            p=self.width-max(height(r) for r in v)-2
            B={i:bounds(r,p) for i,r in zip(ids,v)}
            j=max(ids,key=lambda i:(B[i][0],-i));lo=B[j][0]
            C=[i for i in ids if B[i][1]>lo or B[i][1]==lo and i<=j]
        else:C=ids;self.stat['interval_refused_lane_count']+=1
        self.stat['interval_candidates']+=len(ids);self.stat['interval_survivors']+=len(C)
        j=C[0]
        for i in C[1:]:
            if self.sign(rows[i],rows[j])>0:j=i
        return j
    def project(self,rows,D,limit,rule='maximin'):
        rows=tuple(rows);K=len(rows);assert 0<K<=D and rule in ('maximin','additive')
        assert all(r and all(n>0 for n in r.values()) for r in rows)
        if K==1:return (D,)
        # D multiplier in seed and deficit comparisons; use common path
        # only when these also fit the declared accumulator width.
        z=self.common(rows,limit,D.bit_length()+1)
        if z is not None:
            A,L=z;S=sum(A);M=D-K+1
            m=[ceil_pos(M*a,S) for a in A]
            for _ in range(D-sum(m)):
                j=0
                for i in range(1,K):
                    c=m[i]*A[j]-m[j]*A[i] if rule=='maximin' else (m[i]-m[j])*S-D*(A[i]-A[j])
                    if c<0:j=i
                m[j]+=1
            return tuple(m)
        S=total(rows);M=D-K+1
        p=self.width-height(S)-D.bit_length()-2
        clipped=max(0,(len(S)-1).bit_length())>self.width-D.bit_length()-2
        if not clipped:
            Sl,Sh=bounds(S,p);assert Sh>0
        m=[]
        for a in rows:
            if clipped:lo,hi=1,M
            else:
                al,ah=bounds(a,p)
                lo=max(1,ceil_pos(M*al,Sh));hi=min(M,ceil_pos(M*ah,Sl) if Sl>0 else M)
            assert lo<=hi
            # ceil(M*A/S) is first k with k*S >= M*A.
            while lo<hi:
                k=(lo+hi)//2
                if self.sign(S,a,k,M)>=0:hi=k
                else:lo=k+1
                self.stat['ceil_bisections']+=1
            m.append(lo)
        assert sum(m)<=D
        for _ in range(D-sum(m)):
            j=0
            for i in range(1,K):
                if rule=='maximin':c=self.sign(rows[j],rows[i],m[i],m[j])
                else:
                    v=diff(S,rows[i],m[i]-m[j],D);merge(v,rows[j],D)
                    c=self.sign(v)
                if c<0:j=i
            m[j]+=1
        self.stat['lane_projection']+=1
        return tuple(m)
    def robust_project(self,rows,D):
        """Explicit DIFFERENT ticket law using bounded outward upper masses.
        Does not require resolving exact seed deficits or ties. Returns a
        rigorous coordinate-wise domination factor against input masses."""
        rows=tuple(rows);K=len(rows);assert 0<K<=D
        if K==1:return (D,),F(1)
        S=total(rows);M=D-K+1
        # With N positive lanes H-L <= N; preflight room for H and D*H
        # as well as the mantissa. If insufficient, balanced tickets still
        # dominate coordinate-wise and do not use large denominators.
        N=sum(map(len,rows));budget=self.width-D.bit_length()-2
        if budget<1 or (N-1).bit_length()>budget-1:
            q,r=divmod(D,K);m=tuple(q+int(i<r) for i in range(K))
            self.stat['robust_uniform']+=1;self.stat['robust_projections']+=1
            return m,F(q,D)
        p=budget-1-height(S)
        B=tuple(bounds(a,p) for a in rows)
        L=sum(t[0] for t in B);A=tuple(t[1] for t in B);H=sum(A)
        assert min(A)>0 and H>0 and 0<=L<=H and H.bit_length()<=budget+1
        m=[ceil_pos(M*a,H) for a in A]
        for _ in range(D-sum(m)):
            j=0
            for i in range(1,K):
                if m[i]*A[j]<m[j]*A[i]:j=i
            m[j]+=1
        # Since each Hi bounds positive Ai scaled and each coordinate gets
        # >=1 ticket, also a safe nonvacuous lower bound when L=0.
        lam=max(F(1,D),F(M*L,D*H))
        self.stat['robust_projections']+=1
        self.stat['robust_upper_payload_bits']=max(self.stat['robust_upper_payload_bits'],H.bit_length())
        self.stat['robust_max_round_slack']=max(self.stat['robust_max_round_slack'],H-L)
        assert sum(m)==D and min(m)>0
        return tuple(m),lam
    def exact_state(self,rows,limit=None):
        rows=tuple(rows)
        cap=None if self.cap is None else self.cap-(limit.bit_length() if limit is not None else max(0,height(total(rows))))
        z=ints(rows,cap)
        if z is None:self.stat['refused_exact_state']+=1;raise Unresolved('exact state payload')
        A,L=z;g=gcd(*A);assert g>0
        V=tuple(a//g for a in A)
        self.stat['exact_states']+=1;self.stat['exact_state_bits']=max(self.stat['exact_state_bits'],max(map(int.bit_length,V)))
        return V
    def score(self,a,Z,mode='exact'):
        assert Z>0
        if mode=='exact':
            cap=None if self.cap is None else self.cap-Z.bit_length()
            z=ints((a,),cap)
            if z is None:self.stat['refused_exact_score']+=1;raise Unresolved('exact probability payload')
            V,L=z;q=F(V[0],L*Z)
            self.stat['score_materialized']+=1
            self.stat['score_den_bits']=max(self.stat['score_den_bits'],q.denominator.bit_length())
            assert 0<q<=1;return q
        if mode=='interval':
            if (len(a)-1).bit_length()>self.width-2:raise Unresolved('interval score lane count')
            p=self.width-height(a)-2
            lo,hi=bounds(a,p)
            return (lo,hi,-p,Z)  # [lo,hi] * 2**(-p) / Z
        assert mode=='none';return None
