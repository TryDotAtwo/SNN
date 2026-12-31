"""Exact additive-physical-code maximization of a finite symbolic
raw likelihood function. No complete bank enumeration, no per-use
parameter choices. One weighted decision DAG DP and exact dyadic
fee comparison; skipped choices pay actual cheapest admissible fee."""
from fractions import Fraction as F
from latent_capture_factor import cap
from pretrain_native_record_key_exact_20261231 import cmp as scaled_cmp,Arithmetic
from stack_condition_core import Refused
class ScoreCompare:
    def __init__(self,max_comparisons=None,max_cross_bits=None,max_mantissa_bits=0):
        self.ccap=cap(max_comparisons);self.bcap=cap(max_cross_bits);self.mcap=cap(max_mantissa_bits)
        self.calls=self.direct=self.interval_rounds=self.peak_cross_bits=self.peak_mantissa=0
    def cmp(self,a,ca,b,cb):
        """Compare a*2^-8ca vs b*2^-8cb exactly or Refused."""
        if self.ccap is not None and self.calls>=self.ccap:raise Refused("score comparison cap")
        self.calls+=1
        if not a or not b:return(bool(a)>bool(b))-(bool(a)<bool(b))
        if a==b:return(cb>ca)-(cb<ca)
        w=max(a.numerator.bit_length()+b.denominator.bit_length(),b.numerator.bit_length()+a.denominator.bit_length())
        if self.bcap is None or w<=self.bcap:
            self.direct+=1;self.peak_cross_bits=max(self.peak_cross_bits,w)
            # No giant 2^codebits allocation: actual cross products
            # and exact mantissa/exponent comparison.
            return scaled_cmp((a.numerator*b.denominator,-8*ca),(b.numerator*a.denominator,-8*cb))
        p=max(3,min(w,max(a.numerator.bit_length(),a.denominator.bit_length(),b.numerator.bit_length(),b.denominator.bit_length())))
        if self.mcap is not None:p=min(p,self.mcap)
        while p>=3:
            X=Arithmetic(p);self.interval_rounds+=1;self.peak_mantissa=max(self.peak_mantissa,p)
            z=X.compare(X.shift(X.point(a),-8*ca),X.shift(X.point(b),-8*cb))
            if z is not None:return z
            # At width w interval rounding can still be non-exact
            # for arbitrary rational denominators; no false tie.
            q=p*2
            if self.mcap is not None:q=min(q,self.mcap)
            elif q>w*2:break # explicit direct-width-derived probe bound
            if q<=p:break
            p=q
        raise Refused("score comparison unresolved")
    def report(self):return dict(comparisons=self.calls,exact_cross=self.direct,interval_rounds=self.interval_rounds,peak_cross_bits_upper=self.peak_cross_bits,peak_mantissa_bits=self.peak_mantissa)
def likelihood(A,events):
    """Independent framed observation likelihoods with integer
    multiplicities; a continuous tape is one prefix/STOP root,
    not product of overlapping prefixes."""
    z=A.one
    for r,n in events:
        if type(n)!=int or n<1 or type(r)!=int or not 0<=r<len(A.N):raise ValueError("counted event")
        q=A.one;k=r
        while n:
            if n&1:q=A.mul(q,k)
            n>>=1
            if n:k=A.mul(k,k)
        z=A.mul(z,q)
    return z
def maximize(A,L,fees,fixed=0,allowed=None,compare=None,max_dp_nodes=None):
    """Exact menu argmax under actual additive serialized fees.
    Ties: cheaper actual code, then lexicographic group choices.
    Proof only if all comparisons resolved. No model enumeration."""
    C=ScoreCompare()if compare is None else compare;cap(max_dp_nodes)
    B=tuple(tuple(v)for v in fees)
    if len(B)!=A.n or any(len(v)!=n or any(type(x)!=int or x<0 for x in v)for n,v in zip(A.D,B))or type(fixed)!=int or fixed<0:raise ValueError("actual additive code")
    D=tuple(tuple(range(n))for n in A.D)if allowed is None else tuple(tuple(v)for v in allowed)
    if len(D)!=A.n or any(not v or tuple(sorted(set(v)))!=v or any(type(x)!=int or not 0<=x<n for x in v)for n,v in zip(A.D,D)):raise ValueError("allowed choices")
    cheap=tuple(min(v,key=lambda x:(B[g][x],x))for g,v in enumerate(D));P=[0]
    for g,x in enumerate(cheap):P.append(P[-1]+B[g][x])
    # Cheapest actual feasible witness; exact mass by actual same
    # assignment. Remains useful if DP proof refuses.
    seed=A.eval(L,cheap);live=A.reachable((L,));V={};nodes=edges=0
    try:
        for i in live:
            if max_dp_nodes is not None and nodes>=max_dp_nodes:raise Refused("MDL DP node cap")
            nodes+=1;g,x=A.N[i]
            if g==A.n:V[i]=(i,0,None);continue
            q=None
            for j in D[g]:
                edges+=1;k=x[j];leaf,c,t=V[k];fee=B[g][j]+P[A.head(k)]-P[g+1]+c
                if q is None:r=1
                else:r=C.cmp(A.N[leaf][1],fee,A.N[q[0]][1],q[1])
                if r>0 or r==0 and(fee,j)<(q[1],q[2]):q=(leaf,fee,j)
            V[i]=q
        leaf,c,j=V[L];cost=fixed+P[A.head(L)]+c;d=list(cheap);i=L
        while A.head(i)<A.n:
            g,x=A.N[i];j=V[i][2];d[g]=j;i=x[j]
        d=tuple(d);p=A.N[leaf][1]
        if fixed+sum(B[g][j]for g,j in enumerate(d))!=cost or A.eval(L,d)!=p:raise RuntimeError("exact traceback/fee")
        return dict(certified=True,assignment=d,mass=p,fee_bytes=cost,positive=bool(p),dp_nodes=nodes,edges=edges,comparison=C.report(),reason=None)
    except Refused as e:
        return dict(certified=False,assignment=cheap,mass=seed,fee_bytes=fixed+P[-1],positive=bool(seed),dp_nodes=nodes,edges=edges,comparison=C.report(),reason=str(e))
