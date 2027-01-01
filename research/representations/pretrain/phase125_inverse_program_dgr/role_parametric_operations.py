"""Role-parametric local semantic operations; code-only integration helper.

An actual causal binder supplies a typed view and a complete finite
representative call menu. This helper does not discover raw boundaries,
infer a data symmetry, or assert equivariance of arbitrary callbacks.
The equality view is for genuinely opaque ports only; byte-sensitive
operations must retain their actual structure/relations.

The fixed-gate fit is EXACT over its finite offered read-only rows,
provided the whole capture/writer trajectory is independent of those
rows, and the actual outer physical tariff depends only on row-table
length. Unknown state-affecting calls need the dynamic all-use replay.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from predictive_state_operations import Refused
from causal_native_package import u,blob,Reader,finish
from event_cursor_gate_v2 import Profile

@dataclass(frozen=True)
class View:
    key:bytes
    vals:tuple

def equality_view(mode,ports):
    """mode = actual invariant code; ports = ordered (sort,opaque)
    with None explicit absent. Caller owns exact typed identity;
    only canonical immutable hash/equality values are legal.
    First-appearance class references are canonical under arbitrary
    equality-atom renaming, including aliases across positions.
    No byte/position content inspected here.
    """
    if type(mode)is not bytes:raise ValueError('actual invariant port code')
    P=tuple(ports);D={};values=[];out=[blob(mode),u(len(P))]
    for t,x in P:
        if type(t)is not bytes:raise ValueError('actual opaque sort code')
        if x is None:j=0
        else:
            k=t,x
            j=D.get(k)
            if j is None:j=len(values)+1;D[k]=j;values.append(k)
        out.append(blob(t)+u(j))
    return View(b''.join(out),tuple(values))

@dataclass(frozen=True,order=True)
class Call:
    op:int
    refs:tuple=()
    def __post_init__(self):
        A=tuple(self.refs)
        if type(self.op)is not int or self.op<0 or any(type(i)is not int or i<0 for i in A):raise ValueError('actual typed call references')
        object.__setattr__(self,'refs',A)
    def wire(self):return u(self.op)+u(len(self.refs))+b''.join(map(u,self.refs))
    @classmethod
    def read(cls,w):
        R=Reader(w);x=cls(R.uint(),tuple(R.uint()for _ in range(R.uint())));finish(R,x.wire());return x

class Table:
    """Actual canonical sparse role row wire. Unlisted orbit is OFF,
    not an inferred answer. Outer provider CP pays the actual binder,
    operation-bank definition, event/writer route and gate separately.
    """
    def __init__(self,rows=()):
        A=tuple(sorted(rows,key=lambda z:z[0]))
        if len({k for k,c in A})!=len(A) or any(type(k)is not bytes or not isinstance(c,Call)for k,c in A):raise ValueError('actual unique orbit rows')
        self.A=A;self.D=dict(A)
    @staticmethod
    def rowwire(k,c):return blob(k)+blob(c.wire())
    @staticmethod
    def size(n,b):return 4+len(u(n))+b
    def wire(self):return b'RLT1'+u(len(self.A))+b''.join(self.rowwire(k,c)for k,c in self.A)
    @classmethod
    def read(cls,w):
        R=Reader(w)
        if R.raw(4)!=b'RLT1':raise ValueError('role table')
        T=cls(tuple((R.blob(),Call.read(R.blob()))for _ in range(R.uint())));finish(R,T.wire());return T
    def call(self,view,apply):
        c=self.D.get(view.key)
        if c is None:return None
        # apply is actual typed primitive/provider, same immutable
        # snapshot; no hidden access to raw target or future.
        if any(i>=len(view.vals)for i in c.refs):raise ValueError('actual valid representative role')
        return apply(c.op,tuple(view.vals[i]for i in c.refs))

@dataclass
class _Acc:
    matches:Counter
    bad:int=0
    potential:int=0
    count:int=0
    upper:int=0
    def profile(self):return Profile(tuple(self.matches.items()),self.bad,self.potential,self.count,self.upper)

def source_profiles(S,records,menu,render,work):
    """One streamed complete finite fixed-trajectory offer pass.

    records: all actual ordered (Boundary,View), causal old effects
    already fixed. menu(view) returns all representative Call choices
    offered for THIS orbit (stable across its actual invocations).
    render(call,view) -> actual immutable nonempty bytes or None,
    pure read-only under same staged state. Raw suffix is used only
    to score offers, never to construct causal binder values here.

    Work refusal is unresolved; no partial profile is used. Named
    counts are not an allocator/RSS cap. Caller actual physical limit
    and provider work/limb accounting remain authoritative.
    """
    P={};C0={};previous=None;named=0
    for B,V in records:
        d,i,e=B.doc,B.pos,B.end
        if not 0<=d<len(S.raw)or not 0<i<=e<=len(S.raw[d]):raise ValueError('actual causal boundary')
        if previous is not None:
            q,x,y=previous
            if d<q or d==q and(i<=x or i!=y)or d!=q and y!=len(S.raw[q]):raise ValueError('complete actual cursor schedule')
        previous=(d,i,e)
        C=tuple(sorted(set(menu(V))));k=V.key
        if any(not isinstance(c,Call)or any(j>=len(V.vals)for j in c.refs)for c in C):raise ValueError('actual typed representative menu')
        work.charge(1,named,'role_actual_invocation')
        if k not in C0:
            work.charge(len(C),named+len(C)+1,'role_new_orbit')
            P[k]={c:_Acc(Counter())for c in C};C0[k]=C;named+=len(C)+1
        elif C0[k]!=C:raise ValueError('one complete actual menu per orbit')
        for c,A in P[k].items():
            work.charge(1,named,'role_actual_call');A.count+=1
            w=render(c,V)
            if w is None:continue
            if type(w)is not bytes or not w:raise ValueError('proper nonempty offered output')
            n=min(len(w),e-i);A.potential+=n;A.upper+=S.upper(d,i,i+n)
            for j in range(n):
                work.charge(1,named,'role_actual_cursor_byte')
                if S.raw[d][i+j]!=w[j]:A.bad+=1;break
                p=F(S.p(d,i+j))
                if not 0<p<=1:raise ValueError('actual old positive target')
                if p not in A.matches:
                    work.charge(0,named+1,'role_profile_group');named+=1
                A.matches[p]+=1
    if previous is not None and previous[2]!=len(S.raw[previous[0]]):raise ValueError('actual final cursor extent')
    return {k:{c:A.profile()for c,A in D.items()}for k,D in P.items()}

@dataclass(frozen=True)
class Pick:
    table:object
    lower:int
    upper:int
    raw:object
    fee:object
    status:str

def pick_fixed_gate(profiles,alpha,bits,work,old_bytes,fixed_bytes,encode,
                    cp_cap=None,framed=False,incumbent=0,defaults=None):
    """Exact finite outer-cost DP over physical row-count/row bytes.
    fixed_bytes is actual total surrounding CP size incl old base,
    actual binder/route/op-bank/gate, excluding RLT1 table or blob.
    encode(Table) returns actual complete CP; caller DECLARES total
    length exactly fixed_bytes+Table.size (or len(blob(table)) if
    framed). An arbitrary other compression/layout needs separate
    exact repricing/search, not this DP.

    OFF has zero incremental fee and score. All tick enclosures
    independent of labels, actual raw profile only. Winning CP is
    a source proposal pending independent full decoded replay.
    """
    a=F(alpha)
    if not 0<a<1 or type(bits)is not int or bits<2 or type(old_bytes)is not int or old_bytes<0 or type(fixed_bytes)is not int or fixed_bytes<old_bytes or type(incumbent)is not int or incumbent<0 or cp_cap is not None and cp_cap<old_bytes:raise ValueError('actual nonnegative fee/positive reserve')
    S=1<<bits
    def full(n,b):
        z=Table.size(n,b);return fixed_bytes+z+(len(u(z))if framed else 0)
    # (actual row count, sum physical row bytes) -> lower, path, upper
    if defaults is not None and set(defaults)!=set(profiles):raise ValueError('one complete default profile per observed orbit')
    D={(0,0):(0,(),0)}
    for k,A in sorted(profiles.items()):
        B=[]
        for c,P in A.items():
            l,h=P.value(a,bits,work);b=len(Table.rowwire(k,c))
            B.append((c,b,l,h))
        dl,dh=(0,0)if defaults is None else defaults[k].value(a,bits,work)
        E={q:(l+dl,path,h+dh)for q,(l,path,h)in D.items()}
        for (r,n),(l,path,h)in D.items():
            for c,b,cl,ch in B:
                key=r+1,n+b
                if cp_cap is not None and full(*key)>cp_cap:continue # monotone actual fee
                work.charge(1,2*len(D)+2*len(E)+len(path)+1,'role_fixed_gate_dp')
                t=E.get(key);nl=l+cl;nh=h+ch
                E[key]=(nl,path+((k,c),),nh if t is None else max(nh,t[2]))if t is None or nl>t[0]else(t[0],t[1],max(nh,t[2]))
        D=E
    best=upper=incumbent;win=None;raw=fee=None
    for (r,n),(l,path,h)in D.items():
        if not r and defaults is None:continue
        if cp_cap is not None and full(r,n)>cp_cap:continue
        f=8*S*(full(r,n)-old_bytes);upper=max(upper,h-f)
        if l-f>best:
            T=Table(path);cp=encode(T)
            if type(cp)is not bytes or len(cp)!=full(r,n):raise ValueError('actual full code tariff')
            best=l-f;win=T;raw=(l,h);fee=f
    # h at a DP state can be from another assignment; recompute
    # actual selected table's raw interval before reporting it.
    if win is not None:
        l=h=0
        for k,A in profiles.items():
            c=win.D.get(k)
            p=A[c]if c is not None else None if defaults is None else defaults[k]
            if p is not None:
                z=p.value(a,bits,work);l+=z[0];h+=z[1]
        if l-fee!=best:raise AssertionError('actual selected role score')
        raw=l,h
    return Pick(win,best,max(best,upper),raw,fee,'complete fixed-gate finite representative menu; other rates/structures unresolved')

def relaxed_gate_upper(profiles,lo,hi,bits,work):
    """Safe all-row raw upper on common gate bracket. Each orbit may
    choose OFF or any actual representative independently. Ignore
    physical fee here; caller subtracts certified minimum actual
    wrapper/row fee, or retains zero as exact OFF incumbent.
    """
    lo,hi=F(lo),F(hi)
    if not 0<=lo<=hi<=1 or lo==1:raise ValueError('actual positive reserve bracket')
    z=0
    for A in profiles.values():z+=max((0,*(p.box_upper(lo,hi,bits,work)for p in A.values())))
    return z

@dataclass(frozen=True)
class WholePick:
    cp:object
    table:object
    tickets:object
    lower:int
    upper:object
    raw:object
    fee:object
    complete:bool
    width_upper:int
    nodes:int
    points:int
    status:str

def fit_all_rates(profiles,bits,work,old_bytes,fixed_bytes,encode,
                  cp_cap=None,framed=False,incumbent=0,seed_tickets=(),defaults=None):
    """Exact all positive primitive common gate rates AND finite
    representative tables, to directed enclosures, or explicit partial.

    Reuse the existing <8-bit reserve rounding proof UNIFORMLY across
    all possible row selections. fixed_bytes excludes both Table
    and Gate; encode(Table,b,a) must give actual complete canonical
    CP with the declared additive gate and (optional) table blob fee.
    No arbitrary rate width. OFF external old CP is always a choice.
    Raw profiles must be complete, disjoint independent route choices.
    """
    from math import gcd
    from heapq import heappop,heappush
    if type(bits)is not int or bits<2 or type(old_bytes)is not int or old_bytes<0 or type(fixed_bytes)is not int or fixed_bytes<old_bytes or type(incumbent)is not int or incumbent<0 or cp_cap is not None and cp_cap<old_bytes:raise ValueError('actual same-source physical fee contract')
    S=1<<bits;best=incumbent;winner=table=rate=raw=fee=None
    nodes=points=0;upperdone=incumbent;W=0;globalU=None;seen=set();H=[];serial=0
    def result(U,complete,status):return WholePick(winner,table,rate,best,U,raw,fee,complete,W,nodes,points,status)
    try:
        # A no-match read-only terminal is dominated by OFF under
        # the actual monotone fee and independent single route law.
        if defaults is not None:
            if set(defaults)!=set(profiles):raise ValueError('one complete default profile per actual orbit')
            P={k:dict(A)for k,A in profiles.items()}
        else:
            P={k:{c:p for c,p in A.items()if p.matched}for k,A in profiles.items()}
            P={k:A for k,A in P.items()if A}
        if not P:return result(best,True,'all actual terminal roles absent or no-match')
        B={k:{c:len(Table.rowwire(k,c))for c in A}for k,A in P.items()}
        def offered(k,A):return tuple(A.values())+(()if defaults is None else(defaults[k],))
        N=sum(max(p.active for p in offered(k,A))for k,A in P.items())
        D=3*N//8+3;W=2*len(u(D))
        minrows,minrow=(1,min(b for A in B.values()for b in A.values()))if defaults is None else(0,0)
        def full(w,n,b):
            z=Table.size(n,b);return fixed_bytes+w+z+(len(u(z))if framed else 0)
        rawU=sum(max(p.ceiling(bits,work)for p in offered(k,A))for k,A in P.items())
        globalU=max(best,rawU-8*S*(full(2,minrows,minrow)-old_bytes))
        if globalU<=best:return result(best,True,'all-rate all-table raw/code exclusion')
        cap=old_bytes+(rawU-best-1)//(8*S)
        if cp_cap is not None:cap=min(cp_cap,cap)
        W=min(W,cap-full(0,minrows,minrow))
        if W<2:return result(best,True,'all positive physical gate widths excluded')
        def point(b,a):
            nonlocal best,winner,table,rate,raw,fee,points,upperdone
            if type(b)is not int or type(a)is not int or b<1 or a<1:raise ValueError('actual positive proposed tickets')
            d=gcd(b,a);b//=d;a//=d
            if (b,a)in seen:return
            w=len(u(b))+len(u(a))
            if w>W or full(w,minrows,minrow)>cap:return
            work.charge(1,len(seen)+len(H),'role_gate_point');seen.add((b,a));points+=1
            R=pick_fixed_gate(P,F(a,a+b),bits,work,old_bytes,fixed_bytes+w,
                              lambda T:encode(T,b,a),cap,framed,best,defaults)
            upperdone=max(upperdone,R.upper)
            if R.table is not None:
                z=encode(R.table,b,a)
                if len(z)!=full(w,len(R.table.A),sum(len(Table.rowwire(k,c))for k,c in R.table.A)):raise ValueError('actual canonical joint fee')
                winner,table,rate,raw,fee,best=z,R.table,(b,a),R.raw,R.fee,R.lower
        point(1,1)
        for b,a in seed_tickets:point(b,a)
        def alpha(Q):
            a,b,c,d=Q;return F(a,a+d),F(b,b+c) # a-ticket low/high, b-ticket low/high
        def bound(Q,w):
            l,h=alpha(Q)
            # Actual mandatory row bytes per chosen orbit, common
            # fixed outer + minimum count/blob fields for nonempty.
            v=0
            for k,A in P.items():
                v+=max((0 if defaults is None else defaults[k].box_upper(l,h,bits,work),*(p.box_upper(l,h,bits,work)-8*S*B[k][c]for c,p in A.items())))
            common=fixed_bytes+w+4+1+int(framed)-old_bytes
            return min(globalU,max(0,v-8*S*common))
        def push(Q,w):
            nonlocal serial
            if full(w,minrows,minrow)>cap:return
            work.charge(1,len(H)*5+len(seen),'role_gate_frontier')
            v=bound(Q,w)
            if v>best:serial+=1;heappush(H,(-v,serial,w,Q))
        def tier(w):return (1 if w==1 else 1<<(7*(w-1))),(1<<(7*w))-1
        for w in range(2,W+1):
            for wa in range(1,w):
                a,b=tier(wa);c,d=tier(w-wa);push((a,b,c,d),w)
        while H and -H[0][0]>best:
            _,_,w,Q=heappop(H);nodes+=1
            work.charge(1,len(H)*5+len(seen),'role_gate_node')
            a,b,c,d=Q
            if a==b and c==d:
                if gcd(a,c)==1:point(c,a)
                continue
            choices=[]
            if a<b:
                m=(a+b)//2;choices.append(((a,m,c,d),(m+1,b,c,d)))
            if c<d:
                m=(c+d)//2;choices.append(((a,b,c,m),(a,b,m+1,d)))
            def span(R):
                z=tuple(alpha(x)for x in R);return max(h-l for l,h in z)
            for x in min(choices,key=span):push(x,w)
        return result(max(best,upperdone),True,'complete all positive-rate finite offered role tables (directed enclosure)')
    except (Refused,MemoryError,RecursionError)as e:
        # A resource refusal may occur mid-frontier construction; the
        # all-table global bound, not a partially populated heap, is
        # authority. No proof of optimum from a partial search.
        return result(None if globalU is None else max(best,upperdone,globalU),False,'resource partial: '+(str(e)or type(e).__name__))
