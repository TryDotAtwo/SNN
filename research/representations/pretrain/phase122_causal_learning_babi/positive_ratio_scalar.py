"""Exact all-use finite scalar admission for one proper direct raw arm.

At each nonoverlapping source launch, matched factor
(1+a*t)/(1+b*t), a>=b>0 (old event probability<=1); mismatch (1+b*t)^-1.
Actual primitive positive integer ULEB rate fields, fixed other fee.
No Jensen surrogate. Matched log gain increasing concave, mismatch
decreasing convex. Safe box value and derivative sign from opposite
endpoints; monotone boxes solved by feasible extreme, otherwise exact
rational lattice bisection. All finite physical tier caps/data only.
Directed logs, resource partial upper, source-only.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from heapq import heappush,heappop
from reward_transducer_search import uv,Meter,Refuse
from morphology_raw_prequential import log_ticks,ceil,root_neighbor,width_caps

@dataclass(frozen=True)
class Result:
    rate:F
    lower:F
    upper:F
    complete:bool
    boxes:int
    points:int
    work:int

class Law:
    def __init__(self,rows,bits):
        # rows=(a,b), a=0 mismatch, b>0; repeats exact grouped.
        A=Counter((F(a),F(b))for a,b in rows);self.A=tuple((a,b,n)for(a,b),n in A.items()if a);self.M=tuple((b,n)for(a,b),n in A.items()if not a);self.bits=bits;self.B=1<<bits
        if any(b<=0 or a<0 or a and a<b for a,b in A):raise ValueError('proper direct observed event ratios')
    def log(self,q):return log_ticks(q,self.bits)
    def matched(self,a,b,t):return (1+a*t)/(1+b*t)
    def value(self,t):
        lo=hi=0
        for a,b,n in self.A:u,v=self.log(self.matched(a,b,t));lo+=n*u;hi+=n*v
        for b,n in self.M:u,v=self.log(1+b*t);lo-=n*v;hi-=n*u
        return F(lo,self.B),F(hi,self.B)
    def upper(self,l,h):
        u=sum(n*self.log(self.matched(a,b,h))[1]for a,b,n in self.A)-sum(n*self.log(1+b*l)[0]for b,n in self.M)
        return F(u,self.B)
    def global_upper(self):return F(sum(n*self.log(a/b)[1]for a,b,n in self.A),self.B)
    def derivative(self,l,h):
        # d_match decreases, d_mismatch (negative) increases. Directed
        # integer sums avoid giant denominator LCM just for sign.
        B=self.B;lo=hi=0
        for a,b,n in self.A:
            u=(a-b)/((1+a*h)*(1+b*h));v=(a-b)/((1+a*l)*(1+b*l))
            lo+=n*(u.numerator*B//u.denominator);hi+=n*ceil(v.numerator*B,v.denominator)
        for b,n in self.M:
            u=b/(1+b*l);v=b/(1+b*h);lo-=n*ceil(u.numerator*B,u.denominator);hi-=n*(v.numerator*B//v.denominator)
        return lo,hi

def solve(rows,fixed_bits,meter,caps=None,precision=None,accept_first=False):
    rows=tuple(rows);N=len(rows);p=max(8,(8*max(1,N)*max(1,N)).bit_length())if precision is None else int(precision)
    L=Law(rows,p)
    if caps is not None:
        caps=tuple(caps)
        if any(type(x)is not int or x<1 for x in caps):raise ValueError('positive integer actual caps')
    C=width_caps()if caps is None else tuple(sorted(set(caps)|{x for x in width_caps()if x<=max(caps,default=0)}))
    if not C or C[0]<1 or C[-1]>width_caps()[-1]or fixed_bits<0 or p<2:raise ValueError('finite actual physical rate contract')
    fee=lambda t:fixed_bits+8*(len(uv(t.numerator))+len(uv(t.denominator)))
    base=fixed_bits+16;globalU=max(F(0),L.global_upper()-base);best=F(0);rate=F(0);U=F(0);seen={};boxes=0;done=True;work_row=max(1,len(L.A)+len(L.M))
    if globalU<=0:return Result(rate,best,best,True,0,0,meter.work)
    def point(t):
        nonlocal best,rate,U
        if t not in seen:
            meter.charge(work_row,len(seen)+1);a,b=L.value(t);f=fee(t);seen[t]=(a-f,b-f);U=max(U,b-f)
            if a-f>best:best=a-f;rate=t
        return seen[t]
    try:
        for _,d,n in sorted((i+j,d,n)for i,d in enumerate(C)for j,n in enumerate(C)):
            meter.charge();nominal=fixed_bits+8*(len(uv(d))+len(uv(n)))
            if globalU+base-nominal<=best:continue
            H=[];serial=0
            def push(l,h):
                nonlocal serial
                if l>h:return
                meter.charge(work_row,len(seen)+len(H)+1);u=L.upper(l,h)-nominal
                if u>best:serial+=1;heappush(H,(-u,serial,l,h))
            push(F(1,d),F(n))
            while H:
                v,j,l,h=heappop(H);u=-v;boxes+=1
                if u<=best:continue
                if l==h:point(l);continue
                meter.charge(work_row,len(seen)+len(H));a,b=L.derivative(l,h)
                if a>=0:point(h);continue
                if b<=0:point(l);continue
                # Exact feasible nearest sides around interior midpoint.
                m=(l+h)/2;A=root_neighbor(m,d,n);left=max((q for q in A if l<=q<=m),default=l);right=min((q for q in A if m<=q<=h),default=h)
                if left==l and right==h:point(l);point(h)
                else:
                    push(l,left);push(right,h)
                if accept_first and best>0:
                    done=False;return Result(rate,best,max(best,U,globalU),done,boxes,len(seen),meter.work)
    except Refuse:done=False
    return Result(rate,best,max(best,U,F(0)if done else globalU),done,boxes,len(seen),meter.work)

def source_rows(F0,A):
    """Actual KWR/KCP fixed candidate all-use rows from source ledger."""
    return tuple((F0.S.Q[z].inverse/F0.N[z]if match else F(0),1/F0.Z[z])for z,match in A)

