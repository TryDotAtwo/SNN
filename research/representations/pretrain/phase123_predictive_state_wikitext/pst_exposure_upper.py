"""Paid PST guard screening from compact source sufficient statistics.

No full per-guard atom histogram, row menu or map table required.
Directed additive inverse-base moments by observed byte; exact Jensen
upper over ALL normalized proper additive rows, nonnegative subset/
arbitrary-new-state envelope and all-width paid dual. Optional actual
compact byte range index (rent vs build) for repeated guard suffix/
toggle interval queries; exact direct fallback. Chord lower gives
actual primitive one-byte Row CP offers; only full decoded source
replay admits. Current neutral K1 same-map set/toggle scope explicit.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from array import array
from bisect import bisect_left
from heapq import heappush,heappop
from math import ceil
import sys
from predictive_state_operations import (Model,Row,Refused,ticks,ln2_ticks,
    line_neighbors,width_caps_for_row)
from reward_transducer_search import uv
from pst_guard_forest_v2 import tail_bytes,lift_prefix_floor
from pst_compact_acquire_v2 import code_for,as_admit

class Stats:
    """Exact additive surrogate integer moments. J_y=sum ceil(S/p_i)
    over actual source event occurrences. Subtraction of actual subset
    moments safe (same per-event rounding, not interval cancellation).
    """
    def __init__(self,scale,rows=None):
        if type(scale)is not int or scale<1:raise ValueError('actual inverse moment scale')
        self.S=scale;self.D={}if rows is None else dict(rows)
    def copy(self):return Stats(self.S,self.D)
    @property
    def n(self):return sum(n for n,j in self.D.values())
    def add(self,y,n,j):
        a,b=self.D.get(y,(0,0));a+=n;b+=j
        if a<0 or b<self.S*a:raise AssertionError('actual inverse moment subset')
        if a==0:
            if b:raise AssertionError('zero count nonzero moment')
            self.D.pop(y,None)
        else:self.D[y]=(a,b)
    def combine(self,H,sign=1):
        if H.S!=self.S or sign not in(-1,1):raise ValueError('same additive surrogate')
        for y,(n,j)in H.D.items():self.add(y,sign*n,sign*j)
        return self
    def rows(self):
        return tuple((y,n,F(j,self.S*n))for y,(n,j)in sorted(self.D.items()))
    def inverse_lo(self,y):
        n,j=self.D.get(y,(0,0));return max(F(n),F(j-n,self.S))
    def rates(self):return tuple(sorted((y,n,j)for y,(n,j)in self.D.items()))

def mixture_upper(H,bits):
    """Exact continuous maximum of per-byte inverse-mean Jensen upper.

    For normalized positive base reserve + additive byte tickets,
    ratio q_i/p_i=α+β_y/p_i. Jensen group by observed byte:
      F≤Σ n_y log2(α+h_y β_y), h_y=(Σ 1/p_i)/n_y <= J/(S n_y).
    Relax α>=0. Concave KKT common simplex multiplier N by Euler.
    β_y=max(w_y−α/h_y,0), α+Σβ=1; exact sorted linear breakpoints.
    """
    R=H.rows();N=H.n
    if not N:return 0,F(1),()
    if all(n*h<=N for _,n,h in R):return 0,F(1),()
    B={y:1/h for y,n,h in R};W={y:F(n,N)for y,n,h in R}
    if sum(B.values(),F(0))<=1:a=F(0)
    else:
        # f(a)=a+Σ max(w−a*b,0), f(0)=1, decreasing then
        # convex piecewise-linear crosses1 before/at1.
        T=defaultdict(list)
        for y in W:
            q=W[y]/B[y]
            if 0<q<1:T[q].append(y)
        sw=sum(W.values(),F(0));sb=sum(B.values(),F(0));left=F(0);a=None
        for right in sorted(T)+[F(1)]:
            slope=1-sb
            if slope>0:
                z=(1-sw)/slope
                if z>0 and left<=z<=right:a=z;break
            if right==1:break
            for y in T[right]:sw-=W[y];sb-=B[y]
            left=right
        if a is None:raise AssertionError('actual simplex Jensen KKT root')
    X={y:max(F(0),W[y]-a*B[y])for y in W}
    if a+sum(X.values(),F(0))!=1:raise AssertionError('normalized relaxed row')
    U=0
    for y,n,h in R:
        q=a+h*X[y]
        if q<=0:raise AssertionError('positive observed Jensen ratio')
        U+=n*ticks(q,bits)[1]
    return max(0,U),a,tuple((y,x)for y,x in sorted(X.items())if x)

def waterfill(H,budget):
    """Exact max Σ n log(1+h_y t_y), 0<=t_y<=1, Σt<=budget.
    t_y=clip(n_y*x−1/h_y,0,1); sorted rational breakpoints.
    Nonnegative event envelope valid for arbitrary subset of potential
    exposure and up to budget effective new nonneutral state rows.
    """
    R=H.rows();r=F(budget)
    if r<0:raise ValueError('nonnegative available extra mass')
    if not R or not r:return tuple((y,F(0))for y,_,_ in R)
    if r>=len(R):return tuple((y,F(1))for y,_,_ in R)
    E=defaultdict(lambda:[0,F(0)])
    for y,n,h in R:
        b=1/h
        E[b/n][0]+=n;E[b/n][1]-=b
        E[(1+b)/n][0]-=n;E[(1+b)/n][1]+=1+b
    slope=0;offset=F(0);left=F(0);x=None
    for right,(a,b)in sorted(E.items()):
        if slope and slope*right+offset>=r:
            q=(r-offset)/slope
            if left<=q<=right:x=q;break
        slope+=a;offset+=b;left=right
    if x is None:raise AssertionError('actual waterfill resource root')
    T=tuple((y,min(F(1),max(F(0),n*x-1/h)))for y,n,h in R)
    if sum(t for y,t in T)!=r:raise AssertionError('exact extra mass budget')
    return T

def subset_upper(H,budget,bits):
    """Safe raw gain for ANY subset/routing of potential suffix events.
    α<=1, beta_y<=t_y=max new β_sy, Σ t<=#nonneutral new states.
    Each actual log gain <= nonnegative log(1+t_y/p), including
    unchanged old-neutral events. Thus parent suffix covers children.
    """
    T=dict(waterfill(H,budget));U=0
    for y,n,h in H.rows():U+=n*ticks(1+h*T[y],bits)[1]
    return U

def all_width_paid_upper(H,bits,row_bits=32):
    """Raw envelope minus fee for ANY number k of nonneutral NEW rows,
    k>=Σ t. Each actual nontrivial positive PST Row >=4 physical bytes.
    Independent λ<=row_bits ln2 gives safe all-width dual; other actual
    wrapper/map/guard/neutral row fees separately deducted by caller.
    """
    if type(row_bits)is not int or row_bits<=0:raise ValueError('actual physical per-row bit lower')
    S=1<<bits;l,h=ln2_ticks(bits)
    if l<=0:raise ValueError('positive directed ln2 precision')
    lam=F(row_bits*l,S);upper=0;pen=F(0)
    for y,n,b in H.rows():
        t=min(F(1),max(F(0),F(n)/lam-1/b))
        upper+=n*ticks(1+b*t,bits)[1]
        pen+=lam*t
    # Directed lower of penalty in bits; subtract floor ticks.
    p=pen*S*S/h
    return max(0,upper-p.numerator//p.denominator)

class PackedSum:
    """Actual unsigned cumulative inverse surrogate values, exact
    arbitrary width beyond uint64 without N Python integer objects."""
    def __init__(self,max_value):
        self.width=max(1,(max_value.bit_length()+7)//8);self.code=None
        for c,w in (('B',1),('H',2),('I',4),('Q',8)):
            if array(c).itemsize==w and self.width<=w:
                self.code=c;self.width=w;break
        self.A=array(self.code)if self.code is not None else bytearray()
        self.append(0)
    def append(self,x):
        if self.code is not None:self.A.append(x)
        else:self.A.extend(x.to_bytes(self.width,'little'))
    def __len__(self):return len(self.A)if self.code is not None else len(self.A)//self.width
    def __getitem__(self,i):
        if self.code is not None:return int(self.A[i])
        a=i*self.width;return int.from_bytes(self.A[a:a+self.width],'little')
    @property
    def bytes(self):return sys.getsizeof(self.A)

class RangeIndex:
    """Exact per-byte inverse-moment queries, actual packed source
    position+prefix sums optional. Direct compact source scan fallback.
    Rent/build promotion uses actual observed interval lengths vs
    conservative global index query envelope, no invented future prior.
    """
    def __init__(self,tape,bits,work,external_records=0,postings=None,cache_bytes=None):
        self.T=tape;self.bits=bits;self.S=1<<bits;self.W=work;self.B=postings;self.ext=external_records+tape.N+len(tape.P)
        self.V={};self.umax={};self.max_tick=defaultdict(int);self.cnt=defaultdict(int);self.total=defaultdict(int)
        for k,p in tape.P.items():
            if not 0<p<=1:raise ValueError('positive frozen base target')
            work.charge(1,self.ext+len(self.V),'guard_inverse_moment_atoms')
            z=F(self.S)/p;v=(z.numerator+z.denominator-1)//z.denominator;self.V[k]=v;y=k[1]
            self.umax[y]=max(self.umax.get(y,F(0)),1/p-1);self.max_tick[y]=max(self.max_tick[y],v)
            if postings is not None:
                n=len(postings.post[postings.ids[k]]);self.cnt[y]+=n;self.total[y]+=n*v
        self.ext+=len(self.V);self.Y=tuple(sorted(self.max_tick));self.O=[0]
        for D in tape.docs:self.O.append(self.O[-1]+len(D))
        self.O=tuple(self.O);self.pos=None;self.pre=None;self.mask=None;self.records=0;self.payload=0;self.rent=0;self.blocked=False
        self.cache_bytes=cache_bytes
        self.query_quote=sum(2*max(1,(self.cnt[y]if postings is not None else tape.N).bit_length())+1 for y in self.Y)
    def prepare(self):
        if self.pos is not None:return True
        if self.blocked:return False
        W=self.W;N=self.T.N;code=code_for(max(0,N-1))
        V={y:(self.total[y]if self.B is not None else N*self.max_tick[y])for y in self.Y}
        widths={y:max(1,(v.bit_length()+7)//8)for y,v in V.items()}
        # Round native <=64 arrays to actual available type width.
        def wp(w):return next((k for k in(1,2,4,8)if k>=w),w)
        payload=N*array(code).itemsize+sum((self.cnt[y]+1)*wp(widths[y])for y in self.Y)if self.B is not None else N*(array(code).itemsize+max((wp(w)for w in widths.values()),default=1))+sum(wp(w)for w in widths.values())
        names=2*N+len(self.Y)+len(self.T.docs)
        if self.ext+names>W.rc or W.n+N>W.cap or self.cache_bytes is not None and payload>self.cache_bytes or not as_admit(payload):
            self.blocked=True;return False
        try:
            P={y:array(code)for y in self.Y};Q={y:PackedSum(V[y])for y in self.Y};A=defaultdict(int);M=[];i=0
            for D in self.T.docs:
                mask=0
                for k in D:
                    y=k[1];W.charge(1,self.ext+names,'guard_packed_byte_prefix')
                    P[y].append(i);A[y]+=self.V[k];Q[y].append(A[y]);mask|=1<<y;i+=1
                M.append(mask)
        except MemoryError:
            self.blocked=True;W.stats['guard_prefix_allocation_refusal']+=1;return False
        if i!=N:raise AssertionError('actual compact prefix extent')
        self.pos=P;self.pre=Q;self.mask=tuple(M);self.records=names;self.payload=sum(sys.getsizeof(P[y])+Q[y].bytes for y in self.Y)
        return True
    def _ys(self,d):
        if self.mask is None:return self.Y
        m=self.mask[d];A=[]
        while m:z=m&-m;A.append(z.bit_length()-1);m^=z
        return A
    def quote(self,d,a,b):
        if self.pos is None:return b-a
        c=sum(2*max(1,len(self.pos[y]).bit_length())+1 for y in self._ys(d))
        return min(b-a,c)
    def range(self,d,a,b,promote=True):
        if not 0<=a<=b<=len(self.T.docs[d]):raise ValueError('actual source range')
        n=b-a;H=Stats(self.S);W=self.W
        if not n:return H
        if self.pos is None and promote and not self.blocked:
            self.rent+=max(0,n-self.query_quote)
            if self.rent>=self.T.N:self.prepare()
        if self.pos is not None:
            Y=self._ys(d);c=sum(2*max(1,len(self.pos[y]).bit_length())+1 for y in Y)
            if c<n:
                W.charge(c,self.ext+self.records,'guard_index_range')
                lo=self.O[d]+a;hi=self.O[d]+b
                for y in Y:
                    P=self.pos[y];i=bisect_left(P,lo);j=bisect_left(P,hi)
                    if j>i:H.add(y,j-i,self.pre[y][j]-self.pre[y][i])
                return H
        W.charge(n,self.ext+self.records,'guard_direct_moment_range');D=self.T.docs[d]
        for i in range(a,b):
            k=D[i];H.add(k[1],1,self.V[k])
        return H
    def suffix(self,first,parent=None):
        """Shared laminar stats by exact subtraction of parent-only
        prefixes, if actual quoted range work lower than direct child.
        Parent=(actual first map, exact directed surrogate Stats).
        """
        Q=tuple((d,i+1,len(self.T.docs[d]))for d,i in first.items());cost=sum(self.quote(*z)for z in Q);route='direct suffix'
        if parent is not None:
            F0,A=parent
            if any(d not in F0 or F0[d]>i for d,i in first.items()):raise ValueError('actual child support subset')
            R=tuple((d,i+1,first[d]+1 if d in first else len(self.T.docs[d]))for d,i in F0.items())
            other=len(A.D)+sum(self.quote(*z)for z in R)
            if other<cost:
                H=A.copy();self.W.charge(len(A.D),kind='guard_parent_moment_copy')
                for z in R:H.combine(self.range(*z),-1)
                return H,'incremental parent suffix'
        H=Stats(self.S)
        for z in Q:H.combine(self.range(*z))
        return H,route
    def toggle(self,selected,postings):
        """Actual odd-trigger exposure of neutral K2 orbit, streamed
        trigger chronology and range moments, no full atom histogram."""
        H=Stats(self.S)
        if len(selected)==len(postings.atoms):
            for D in self.T.docs:
                for i in range(1,len(D),2):
                    self.W.charge(1,kind='guard_all_trigger_parity');k=D[i];H.add(k[1],1,self.V[k])
            return H
        J,_=postings.positions(selected);it=iter(J);p=next(it,None)
        for d,D in enumerate(self.T.docs):
            a=self.O[d];b=self.O[d+1];prev=0;j=0
            while p is not None and p<b:
                q=p-a+1
                if j&1:H.combine(self.range(d,prev,q))
                prev=q;j+=1;p=next(it,None)
            if j&1:H.combine(self.range(d,prev,len(D)))
        if p is not None:raise AssertionError('actual trigger extent')
        return H
    def stats(self):return dict(moment_atoms=len(self.V),index_records=self.records,index_payload=self.payload,rent=self.rent,blocked=self.blocked)

@dataclass(frozen=True)
class Offer:
    cp:bytes
    paid_lower:int
    raw_lower:int
    fee:int
    guard:bytes
    map:tuple
    byte:int
    alpha:F

def chord_offers(H,umax,M,g,f,old_cp,bits,work,cp_cap,caps=None):
    """Actual one-vertex proper Row offers from aggregate rigorous
    lower bound. Matched u=1/p−1 in [0,U]; concave log chord gives
      Σ log(1+a u)>=C log(1+a U), C=sum u lower/U.
    Nonmatched N0 log(1−a) exact. Stationary source ratio solved by
    original line_neighbors on synthetic derivative-only C,N0 terms.
    Actual CP price; no acceptance without whole decoded replay.
    """
    N=H.n;scale=8*(1<<bits);skel=M.clone(0);row_cap=max(0,cp_cap-(skel.lower_size((g,),work)-len(Row().wire())))
    D=tuple(width_caps_for_row(Row(),row_cap,work,N))if caps is None else tuple(caps)
    best=None
    for y,(n,j)in H.D.items():
        U=umax[y];A=H.inverse_lo(y)-n;N0=N-n
        if not U or A<=N0:continue
        C=A/U;p=1/(1+U);R=((y,C,p,p),)+((((y+1)%256,N0,F(1),F(1)),)if N0 else())
        for cap in D:
            for a in line_neighbors(R,y,cap,work):
                row=Row().vertex(y,a)
                if len(row.wire())>row_cap:continue
                Q=skel.row(1,row).bind((g,),f);z=Q.wire(work)
                if len(z)>cp_cap:continue
                l=ticks(1+a*U,bits)[0];v=C*l;lo=v.numerator//v.denominator
                if N0:lo+=N0*ticks(1-a,bits)[0]
                fee=scale*(len(z)-len(old_cp));o=Offer(z,lo-fee,lo,fee,g,f,y,a)
                if best is None or(o.paid_lower,-len(o.cp))>(best.paid_lower,-len(best.cp)):best=o
    return best

@dataclass
class ScreenResult:
    class_id:int
    guard:bytes
    descendant_raw_upper:int
    single_raw_upper:int
    paid_upper:int
    absorbing:Stats
    toggle:Stats|None
    first:dict
    proposals:tuple
    route:str

class Screen:
    """Neutral K1 same-map single-guard screen over existing Forest.
    Arbitrary proper clone rows upper (stronger than original vertex
    menu), subset envelope for descendants. Full scoring remains actual
    compact acquire/Tape; no unsafe exclusion from chord lower.
    """
    def __init__(self,forest,index,postings,firstmap,old_cp,bits,cp_cap,caps=None):
        if not forest.M.neutral():raise ValueError('neutral one-state exact orbit scope')
        self.G=forest;self.I=index;self.P=postings;self.F=firstmap;self.cp=old_cp;self.bits=bits;self.scale=8*(1<<bits);self.cap=cp_cap;self.caps=caps
        M=forest.M;n=len(M.dispatch);fixed=lift_prefix_floor(M,1,index.W)+2+tail_bytes(M) # positive gain requires nontrivial row >=4B
        self.fee=tuple(fixed+x.field+1+len(uv(n+x.new))-len(uv(n))for x in forest.classes);L=[]
        for j,x in enumerate(forest.classes):L.append(min((self.fee[j],)+tuple(L[h]for h in x.children)))
        self.minfee=tuple(L)
    def raw(self,j,parent=None,toggle=True):
        G=self.G;I=self.I;x=G.classes[j];F0=G.firsts((j,));H,route=I.suffix(F0,parent)
        desc=min(x.upper,subset_upper(H,1,self.bits));a=mixture_upper(H,self.bits)[0]
        Z=None;u=desc
        if toggle:
            keys=self.P.selected(self.F,G.keys(j));Z=I.toggle(keys,self.P);u=min(desc,max(a,mixture_upper(Z,self.bits)[0]))
        return F0,H,Z,desc,u,route
    def offer(self,j,parent=None,toggle=True,incumbent=0):
        F0,H,Z,desc,u,route=self.raw(j,parent,toggle)
        p=u-self.scale*(self.fee[j]-len(self.cp));G=self.G;g=G.classes[j].rep;A=[]
        if p>incumbent and self.fee[j]<=self.cap:
            o=chord_offers(H,self.I.umax,G.M,g,(1,1),self.cp,self.bits,self.I.W,self.cap,self.caps)
            if o is not None:A.append(o)
            if Z is not None:
                o=chord_offers(Z,self.I.umax,G.M,g,(1,0),self.cp,self.bits,self.I.W,self.cap,self.caps)
                if o is not None:A.append(o)
        return ScreenResult(j,g,desc,u,p,H,Z,F0,tuple(sorted(A,key=lambda z:-z.paid_lower)),route)
    def frontier(self,incumbent,cache_records=0,with_toggle=True):
        """Best-first inherited safe branch envelopes; exact screening
        then actual proposal before full menu. Reuses parent suffix
        stats/first map only within explicit retained named budget.
        incumbent callable current verified paid tick lower.
        """
        G=self.G;W=self.I.W;Q=[];cache={};refs={};ret=0;self.tele=defaultdict(int)
        def push(j,u,p):
            z=u-self.scale*(self.minfee[j]-len(self.cp))
            if z<=incumbent()or self.minfee[j]>self.cap:self.tele['subtrees_pruned']+=1;return False
            heappush(Q,(-z,j,u,p));return True
        for j in G.roots:push(j,G.classes[j].upper,None)
        while Q:
            nu,j,u,p=heappop(Q);W.charge(1,kind='guard_moment_frontier')
            A=cache.get(p)
            if p in refs:
                refs[p]-=1
                if not refs[p]:ret-=len(cache[p][0])+len(cache[p][1].D);del refs[p];del cache[p]
            if -nu<=incumbent():self.tele['frontier_pruned']+=1;continue
            # Absorbing suffix first: cheap nonnegative descendant
            # envelope may exclude before computing ANY toggle.
            R=self.offer(j,A,False,incumbent());D=min(u,R.descendant_raw_upper);z=D-self.scale*(self.minfee[j]-len(self.cp))
            if z<=incumbent():self.tele['moment_subtrees_pruned']+=1;continue
            # Tight current guard only if its actual lower fee
            # still permits improvement; descendant search separate.
            if R.paid_upper>incumbent()and self.fee[j]<=self.cap:
                if with_toggle:
                    keys=self.P.selected(self.F,G.keys(j));Z=self.I.toggle(keys,self.P)
                    a=mixture_upper(R.absorbing,self.bits)[0];b=mixture_upper(Z,self.bits)[0];u0=min(D,max(a,b));R.single_raw_upper=u0;R.paid_upper=u0-self.scale*(self.fee[j]-len(self.cp));R.toggle=Z
                    if R.paid_upper>incumbent():
                        o=chord_offers(Z,self.I.umax,G.M,R.guard,(1,0),self.cp,self.bits,W,self.cap,self.caps)
                        if o is not None:R.proposals=tuple(sorted(R.proposals+(o,),key=lambda x:-x.paid_lower))
                if R.paid_upper>incumbent():yield R
                else:self.tele['single_moment_pruned']+=1
            n=len(R.first)+len(R.absorbing.D)
            use=bool(G.classes[j].children)and ret+n<=cache_records
            k=0
            for h in G.classes[j].children:k+=push(h,min(D,G.classes[h].upper),j if use else None)
            if use and k:cache[j]=(R.first,R.absorbing);refs[j]=k;ret+=n
