"""Strong independently proper old-law group odds control.

Q(y|h)/B(y|h) = r(h)^1_A(y) / [1+(r(h)-1) B(A|h)].
The actual unchanged old CP and alphabet Channel plus causal raw suffix
dispatch and primitive positive tickets are serialized. No latent state,
past answer, target-dependent context, or unpriced calibration.
Binary group source fitting uses directed grouped independent endpoint
histograms, natural-log concavity in log odds and physical ticket
rectangles. Source replay on the same decoded CP remains authority.
Source-only; no actual data accessed here.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from math import gcd
from causal_native_package import u,blob,Reader as Code,finish
from predictive_state_operations import Refused,ticks
from pim_gate_select import pred,succ
from broad_mass_learning import FULL,grid_r32,floor,ceil

def rate_wire(r):
    r=F(r)
    if r<=0:raise ValueError('actual positive proper odds')
    return u(r.numerator)+u(r.denominator)
def rate_read(w):
    R=Code(w);r=F(R.uint(),R.uint());finish(R,rate_wire(r));return r
def fee_width(r):return len(rate_wire(r))

class Policy:
    def __init__(self,default=F(1),rules=()):
        self.default=F(default);rules=tuple((s,F(r))for s,r in rules)
        if self.default<=0 or any(type(s)is not bytes or not s or r<=0 for s,r in rules)or len({s for s,r in rules})!=len(rules):raise ValueError('actual proper public suffix odds policy')
        # Redundant rules equal to longest strict ancestor disappear
        # all-history, not merely same finite source.
        D={};T={}
        for s,r in sorted(rules,key=lambda v:(len(v[0]),v[0])):
            fallback=self.choose(s,T,self.default)
            if r!=fallback:
                D[s]=r;p=T
                for y in reversed(s):p=p.setdefault(y,{})
                p[None]=r
        self.rules=tuple(sorted(D.items(),key=lambda x:x[0][::-1]))
        self.trie=T;self.extent=max(map(lambda x:len(x[0]),self.rules),default=0)
    @staticmethod
    def choose(h,T,default):
        r=default;p=T
        for y in reversed(h):
            if y not in p:break
            p=p[y]
            if None in p:r=p[None]
        return r
    def rate(self,h):return self.choose(h,self.trie,self.default)
    def neutral(self):return self.default==1 and not self.rules
    def wire(self):
        # Literal/direct versus physical dictionary and front-coded
        # reversed suffixes. All fields are actual ULEB/blob bytes.
        A=tuple((s[::-1],rate_wire(r))for s,r in self.rules)
        d=rate_wire(self.default)
        a=b'\0'+blob(d)+u(len(A))+b''.join(blob(s)+blob(r)for s,r in A)
        K=tuple(sorted({d,*[r for s,r in A]}));I={w:i for i,w in enumerate(K)}
        p=u(len(K))+b''.join(blob(w)for w in K)+u(I[d])+u(len(A))
        b=b'\1'+p+b''.join(blob(s)+u(I[r])for s,r in A)
        c=b'\2'+p;last=b''
        for s,r in A:
            j=0
            while j<min(len(last),len(s))and last[j]==s[j]:j+=1
            c+=u(j)+blob(s[j:])+u(I[r]);last=s
        return min((a,b,c),key=lambda z:(len(z),z))
    @classmethod
    def read(cls,w):
        R=Code(w);t=R.raw(1)[0];A=[]
        if t==0:
            d=rate_read(R.blob())
            for _ in range(R.uint()):A.append((R.blob()[::-1],rate_read(R.blob())))
        elif t in(1,2):
            K=tuple(rate_read(R.blob())for _ in range(R.uint()));d=K[R.uint()];last=b''
            for _ in range(R.uint()):
                if t==1:s=R.blob()
                else:
                    j=R.uint()
                    if j>len(last):raise ValueError('actual suffix front code')
                    s=last[:j]+R.blob()
                r=K[R.uint()];A.append((s[::-1],r));last=s
        else:raise ValueError('actual odds policy layout')
        P=cls(d,A);finish(R,P.wire());return P

class Model:
    def __init__(self,old,mask,policy):
        if type(old)is not bytes or type(mask)is not int or not 0<mask<FULL or not isinstance(policy,Policy):raise ValueError('actual decoded fixed old odds control')
        from broad_role_transport import Channel
        self.old=old;self.mask=mask;self.channel=Channel.fair(mask);self.policy=policy
    def wire(self):
        return b'BOC1'+blob(self.old)+blob(self.channel.wire())+blob(self.policy.wire())
    @classmethod
    def read(cls,w):
        from broad_role_transport import Channel
        R=Code(w)
        if R.raw(4)!=b'BOC1':raise ValueError('actual odds CP')
        old=R.blob();c=Channel.read(R.blob())
        if not c.binary_set:raise ValueError('actual binary old group')
        P=cls(old,c.groups[0],Policy.read(R.blob()));finish(R,P.wire());return P
    @property
    def paid_bytes(self):return len(self.wire())-len(self.old)
    def ratio(self,h,y,q):
        q=F(q);r=self.policy.rate(h);s=(self.mask>>y)&1
        if not 0<=q<=1:raise ValueError('actual old group mass')
        return (r if s else 1)/(1+(r-1)*q)
    def law(self,h,B):
        B=tuple(map(F,B))
        if len(B)!=256 or min(B)<0 or sum(B)!=1:raise ValueError('actual old proper byte row')
        q=sum(B[y]for y in range(256)if (self.mask>>y)&1);r=self.policy.rate(h);den=1+(r-1)*q
        return tuple(b*(r if (self.mask>>y)&1 else 1)/den for y,b in enumerate(B))
    def reader(self):return Reader(self)
class Reader:
    """Portable exact causal overlay on an actual old row provider.
    Consume observed byte only AFTER emitting current row. External doc
    resets identical to old model; no old state copy is necessary."""
    def __init__(self,M):self.M=M;self.reset()
    def reset(self):self.history=b''
    def law(self,B):return self.M.law(self.history,B)
    def ratio(self,y,q):return self.M.ratio(self.history,y,q)
    def observe(self,y):
        if type(y)is not int or not 0<=y<256:raise ValueError('actual observed byte')
        n=self.M.policy.extent
        self.history=(self.history+bytes([y]))[-n:] if n else b''

@dataclass(frozen=True)
class Profile:
    # D[side][s] -> iterable (q grid integer, count) with each side
    # retaining every event once. Side0 old mass lower, side1 upper.
    scale:int
    D:tuple
    def __post_init__(self):
        if type(self.scale)is not int or self.scale<1 or len(self.D)!=2 or any(len(x)!=2 for x in self.D):raise ValueError('actual q profile shape')
        for a in self.D:
            for d in a:
                if any(type(k)is not int or not 0<=k<=self.scale or type(n)is not int or n<1 for k,n in d)or len({k for k,n in d})!=len(d):raise ValueError('actual directed q counts')
        if any(sum(n for k,n in self.D[0][s])!=sum(n for k,n in self.D[1][s])for s in(0,1)):raise ValueError('actual q endpoint occurrence extent')
    @property
    def N(self):return sum(n for d in self.D[0]for q,n in d)
    def flip(self):
        return Profile(self.scale,tuple(tuple(tuple((self.scale-k,n)for k,n in self.D[1-side][1-s])for s in(0,1))for side in(0,1)))

def value(P,r,bits,W):
    r=F(r)
    if r<=0:raise ValueError('actual positive odds')
    if r<1:return value(P.flip(),1/r,bits,W)
    L=H=0
    for b in(0,1):
        z=0
        for s in(0,1):
            for k,n in P.D[1-b][s]:
                v=(r if s else 1)/(1+(r-1)*F(k,P.scale));z+=n*ticks(v,bits)[b]
                W.charge(1,kind='actual public odds directed profile')
        if b==0:L=z
        else:H=z
    return L,H

def derivative(P,r,side,bits,W):
    """Derivative wrt ln r (natural score); side0 lower objective
    uses old q upper, side1 upper objective uses old q lower."""
    S=1<<bits;l=h=0
    for s in(0,1):
        for k,n in P.D[1-side][s]:
            q=F(k,P.scale);v=n*(s-r*q/(1+(r-1)*q))*S
            l+=floor(v);h+=ceil(v);W.charge(1,kind='actual public odds derivative')
    return F(l,S),F(h,S)
def box_upper(P,l,h,bits,W):
    """All r in positive [l,h] for actual q. Matches monotone
    increasing r, mismatches decreasing. Directed endpoints."""
    z=0
    for s in(0,1):
        r=h if s else l
        for k,n in P.D[0][s]:
            z+=n*ticks((r if s else 1)/(1+(r-1)*F(k,P.scale)),bits)[1]
            W.charge(1,kind='actual public odds bracket upper')
    return z
def tangent_upper(P,l,h,m,side,bits,W):
    # f(log r) concave. ln(h/m)<=h/m-1 and ln(m/l)<=m/l-1,
    # ln2>2/3. Both endpoint directions outward. The actual
    # upper-q objective is not used as a bound on the lower objective;
    # value() upper safely covers either.
    a,b=derivative(P,m,side,bits,W)
    slack=max(F(0),-a*(m/l-1),b*(h/m-1))
    return value(P,m,bits,W)[1]+ceil(slack*F(3,2)*(1<<bits))

def one_side(P,cap,side,bits,W,*,gap=0):
    """Continuous concavity in ln r, monotone derivative; finite
    physical r cap. Exponential right bracketing near neutral avoids
    scanning every bit of a huge unneeded integer bound. Ambiguous or
    requested paid-resolution stop retains upper."""
    l=F(1);h=F(1)
    a,b=derivative(P,l,side,bits,W)
    if b<=0:return l,l,0,True
    while h<cap:
        h=min(2*h,F(cap));a,b=derivative(P,h,side,bits,W)
        if b<0:break
        if a>0:l=h
    if l==h:return h,h,value(P,h,bits,W)[1],True
    if h==cap and a>=0:return h,h,value(P,h,bits,W)[1],True
    sep=F(1,cap*cap);complete=True
    while h-l>=sep:
        m=(l+h)/2;a,b=derivative(P,m,side,bits,W)
        if a>0:l=m
        elif b<0:h=m
        else:complete=False;break
        if gap:
            # |d f/d ln r|<=N, ln(h/l)<=h/l-1, ln2>2/3.
            # Physical score resolution without repeated exact log scans.
            if ceil(P.N*F(3,2)*(h/l-1)*(1<<bits))<=gap:complete=False;break
    m=(l+h)/2
    U=min(box_upper(P,l,h,bits,W),tangent_upper(P,l,h,m,side,bits,W))
    return l,h,U,complete

def fit_profile(P,field_bits,bits,W,*,gap=0,rate_width_cap=None,
                threshold=None,additive_rate_fee=False,proposal_widths=None):
    """All-rate continuous raw upper under physical numerator and
    denominator cap. Finite per-width rational proposals, no integer
    rate enumeration. Complete=true only if both lower/upper envelope
    root brackets separate every primitive rate and the full admitted
    width menu completed (does not identify unknown true endpoint row).

    Additive rate fee optimization only if caller proves standalone
    rate bytes charged once. A shared dictionary may reuse a row, so
    never apply it as a general library exclusion. Optional smaller
    proposal_widths are explicit priority, not excluded rates.
    """
    if type(field_bits)is not int or field_bits<1 or type(bits)is not int or bits<2 or gap<0 or rate_width_cap is not None and (type(rate_width_cap)is not int or rate_width_cap<2):raise ValueError('actual odds physical precision')
    C=(1<<field_bits)-1;w=(field_bits+6)//7
    maxw=2*w if rate_width_cap is None else min(2*w,rate_width_cap)
    if proposal_widths is None:widths=range(2,maxw+1)
    else:
        widths=tuple(sorted(set(proposal_widths)))
        if any(type(z)is not int or not 2<=z<=maxw for z in widths):raise ValueError('actual priority rate widths')
    E={F(1):(0,0)};best=(0,F(1));U=None;complete=False;reason=None
    S=1<<bits;best_paid=-16*S;rate_upper=None
    fallback=P.N*ticks(F(C),bits)[1]
    try:
        br={};U0=0
        for s,Q in((1,P),(-1,P.flip())):
            L=one_side(Q,C,0,bits,W,gap=gap);H=one_side(Q,C,1,bits,W,gap=gap)
            br[s]=(Q,L,H);U0=max(U0,H[2])
        U=U0
        if threshold is not None and U<=threshold:
            return dict(offers=((F(1),0,0,2),),global_upper=U,complete=False,reason='certified raw upper below actual threshold',active=P.N,scope='all actual field-admissible rates; enclosing price separate')
        stopped=False
        for z in widths:
            if additive_rate_fee and U-8*z*S<=best_paid:
                rate_upper=max(best_paid,U-8*z*S);stopped=True;break
            for a in range(max(1,z-w),min(w,z-1)+1):
                A=(1<<min(field_bits,7*a))-1;B=(1<<min(field_bits,7*(z-a)))-1
                for s,(Q,L,H)in br.items():
                    for T in(L,H):
                        for q in(T[0],(T[0]+T[1])/2,T[1]):
                            for p in(pred(q,A,B,W),succ(q,A,B,W),F(1),F(A)):
                                if p is None or not 1<=p<=A or p.numerator>A or p.denominator>B:continue
                                r=p if s==1 else 1/p
                                if r in E:continue
                                v=value(P,r,bits,W);E[r]=v;best=max(best,(v[0],r))
                                best_paid=max(best_paid,v[0]-8*len(rate_wire(r))*S)
        complete=proposal_widths is None and (not stopped) and all(T[2][3] and T[1][3]for T in br.values())
    except (Refused,MemoryError)as e:
        reason=type(e).__name__+': '+str(e)
    if U is None:U=fallback
    # One best lower candidate per ACTUAL ticket width plus neutral;
    # other evaluated candidates still retained for possible sharing.
    out=tuple((r,l,h,len(rate_wire(r)))for r,(l,h)in sorted(E.items()))
    if additive_rate_fee:
        # If menu not complete, raw ceiling minus minimum physical
        # rate width safely dominates every paid rate. Do not claim a
        # tighter upper from a stopped menu with overlapping intervals.
        rate_upper=max(0,max((h-8*len(rate_wire(r))*S for r,(l,h)in E.items()),default=0),U-16*S)
    return dict(offers=out,global_upper=U,rate_only_paid_upper=rate_upper,
                complete=complete,reason=reason,active=P.N,
                scope='fixed actual public context, all rates under explicit physical field cap; full CP pricing separate')

def packed_profiles(raw,mask,q_buffer,contexts,context_count,W,physical,chunk_events,*,records,precision=None):
    """One native-vectorized exact fixed grid histogram pass. The
    actual context IDs must be immutable PREBYTE causal policy classes,
    source-bound by caller. Independent lower/upper endpoint histograms
    suffice exactly for monotone odds objective and derivatives.
    No target probabilities, no old observer, no paired data.
    """
    import numpy as np
    N=len(raw)
    if not 0<mask<FULL or len(q_buffer)!=32*N or len(contexts)!=N or type(context_count)is not int or context_count<1 or type(records)is not int or records<1 or type(chunk_events)is not int or chunk_events<1:raise ValueError('actual public odds source extents')
    # Every histogram has at most S+1 buckets. Choose highest precision
    # admissible by actual retained record budget, not empirical cutoff.
    cap=records//(4*context_count)-1
    if cap<2:raise Refused('actual context q histogram record cap')
    k=min(31,cap.bit_length()-1)
    if precision is not None:k=min(k,precision)
    if k<1:raise Refused('actual directed q histogram precision')
    S=1<<k;nrec=4*context_count*(S+1)
    physical.admit(8*nrec);W.charge(1,nrec,'actual public odds histogram payload')
    H=np.zeros((context_count,2,2,S+1),dtype=np.int64);Y=np.frombuffer(raw,dtype=np.uint8);L=np.array([(mask>>y)&1 for y in range(256)],dtype=np.intp)
    for a in range(0,N,chunk_events):
        b=min(N,a+chunk_events);n=b-a
        physical.admit(8*16*n);W.charge(n,nrec+16*n,'actual packed public odds histogram')
        c=np.asarray(contexts[a:b],dtype=np.int64);z=L[Y[a:b]]
        if np.any(c<0)or np.any(c>=context_count):raise ValueError('actual prebyte context IDs')
        for side in(0,1):
            q=grid_r32(q_buffer,a,b,k,upper=bool(side))
            np.add.at(H,(c,np.full(n,side,dtype=np.intp),z,q),1)
    if int(H.sum())!=2*N:raise ArithmeticError('actual complete q histogram coverage')
    # Avoid simultaneous giant dense+Python dict without resource
    # admission. Each nonzero bucket becomes one named record, physical
    # Python overhead is not same as integer array; hard AS authoritative.
    nonzero=int(np.count_nonzero(H));W.charge(nrec,nrec+nonzero,'actual q histogram sparse export')
    O=[]
    for c in range(context_count):
        D=[]
        for side in(0,1):
            X=[]
            for s in(0,1):
                A=H[c,side,s];I=np.flatnonzero(A);X.append(tuple((int(k),int(A[k]))for k in I))
            D.append(tuple(X))
        O.append(Profile(S,tuple(D)))
    return tuple(O),dict(events=N,precision=k,contexts=context_count,records=nonzero,dense_bytes=8*nrec)

def score_decoded(cp,profiles,contexts,bits,W):
    """Source grouped replay of actual decoded control, where contexts
    are a complete trusted disjoint PREBYTE partition with each suffix
    string exactly sufficient for every decoded policy rule. Caller
    rebind source identity and complete extent. Not a new old query."""
    M=Model.read(cp)
    if len(profiles)!=len(contexts):raise ValueError('actual complete odds scope')
    l=h=N=0
    for P,c in zip(profiles,contexts):
        r=M.policy.rate(c);a,b=value(P,r,bits,W);l+=a;h+=b;N+=P.N
    f=8*M.paid_bytes*(1<<bits)
    return dict(raw=(l,h),paid=(l-f,h-f),events=N,fee=f,cp_bytes=len(cp))

# One-pass source statistic lane. This is a generic calibration bound
# for a binary mass projection of ANY proper frozen causal law.
from morphology_raw_prequential import ln2_ticks

@dataclass(frozen=True)
class OddsMoments:
    N:int
    D0:int;D1:int # scale times sum(s-q) bounds
    V0:int;V1:int # scale times sum(q*(1-q)) bounds
    scale:int
    def __post_init__(self):
        if any(type(z)is not int for z in (self.N,self.D0,self.D1,self.V0,self.V1,self.scale))or self.N<0 or self.scale<1 or not -self.N*self.scale<=self.D0<=self.D1<=self.N*self.scale or not 0<=self.V0<=self.V1<=self.N*self.scale:raise ValueError('actual directed odds moment inventory')
    def __add__(self,b):
        if self.scale!=b.scale:raise ValueError('common actual odds grid')
        return OddsMoments(self.N+b.N,self.D0+b.D0,self.D1+b.D1,self.V0+b.V0,self.V1+b.V1,self.scale)
    def flip(self):return OddsMoments(self.N,-self.D1,-self.D0,self.V0,self.V1,self.scale)
    def proposal(self,sign):
        """Exact robust lower optimum on one side. Infinite proposal
        when V upper zero and positive gradient; physical cap needed."""
        A=self if sign==1 else self.flip()
        if A.D0<=0:return F(1)
        if not A.V1:return None
        return 1+F(A.D0,A.V1)
    def endpoint(self,cap):
        """Maximizer of conservative forward odds upper envelope."""
        if self.D1<=0:return F(1)
        if self.V0>self.D1:return min(F(cap),F(self.V0,self.V0-self.D1))
        return F(cap)
    def bound(self,r,bits,side):
        """Directed lower/upper log2 source score at actual odds r.
        Natural derivative between D-(r-1)V and D-(1-1/r)V.
        All aggregate moments are actual source boxes.
        """
        r=F(r)
        if r<=0 or side not in ('lower','upper'):raise ValueError('actual proper odds box')
        if r<1:return self.flip().bound(1/r,bits,side)
        if r==1 or not self.N:return 0
        # Internal precision from aggregate coefficient magnitude
        # and rational ticket width; no empirical epsilon.
        k=bits+(self.N+1).bit_length()+max(r.numerator.bit_length(),r.denominator.bit_length())
        S=1<<k;lo,hi=ticks(r,k);a,b=ln2_ticks(k)
        if a<=0:raise ArithmeticError('actual positive log2 enclosure')
        log=(F(lo,S),F(hi,S));iv=(F(S,b),F(S,a))
        if side=='lower':
            D=F(self.D0,self.scale);V=F(self.V1,self.scale)
            c=D+V;z=c*(log[0]if c>=0 else log[1])-V*(r-1)*iv[1]
            return floor(z*(1<<bits))
        D=F(self.D1,self.scale);V=F(self.V0,self.scale)
        c=D-V;z=c*(log[1]if c>=0 else log[0])+V*(1-1/r)*iv[1]
        return ceil(z*(1<<bits))
    def upper(self,cap,bits):
        # Two signed sides, and neutral. True all-rate under caller
        # actual physical cap, not solely surrogate proposal upper.
        A=self.flip()
        return max(0,self.bound(self.endpoint(cap),bits,'upper'),A.bound(A.endpoint(cap),bits,'upper'))
    def rate_candidates(self,field_bits,bits,W,*,widths=None,threshold=None):
        """One-pass cheap source-derived offers from actual moments;
        safe all-rate raw upper, actual directed lower certificates.
        Physical enclosing CP tariff/replay separate.
        """
        if type(field_bits)is not int or field_bits<1:raise ValueError('actual odds ticket cap')
        C=(1<<field_bits)-1;w=(field_bits+6)//7;U=self.upper(C,bits)
        if widths is None:widths=range(2,2*w+1)
        else:
            widths=tuple(sorted(set(widths)))
            if any(type(z)is not int or not 2<=z<=2*w for z in widths):raise ValueError('actual offered ticket widths')
        E={F(1):0};reason=None
        if threshold is not None and U<=threshold:
            return dict(offers=((F(1),0,2),),global_upper=U,reason='certified raw moment upper defers rates')
        try:
            for sign in(1,-1):
                z=self.proposal(sign);z=F(C)if z is None else min(F(C),z)
                if z==1:continue
                for n in widths:
                    for a in range(max(1,n-w),min(w,n-1)+1):
                        A=(1<<min(field_bits,7*a))-1;B=(1<<min(field_bits,7*(n-a)))-1
                        for p in(pred(z,A,B,W),succ(z,A,B,W),F(A)):
                            if p is None or p<1 or p.numerator>A or p.denominator>B:continue
                            r=p if sign==1 else 1/p
                            if r in E:continue
                            E[r]=self.bound(r,bits,'lower');W.charge(1,len(E),'actual odds moment rate candidate')
        except (Refused,MemoryError)as e:reason=type(e).__name__+': '+str(e)
        return dict(offers=tuple((r,z,len(rate_wire(r)))for r,z in sorted(E.items())),global_upper=U,reason=reason)

def packed_moments(raw,mask,q_buffer,contexts,context_count,W,physical,chunk_events):
    """Exact directed per-context D,V additive statistics in one
    compact packed old-mass scan. O(N+C) named arithmetic, 6*C
    retained integer records; no old observer. Source context IDs
    actual PREBYTE immutable trajectory, caller certified.
    """
    import numpy as np
    from broad_mass_learning import grid_bits
    N=len(raw);k=grid_bits(N)
    if k<1:raise Refused('actual integer odds moment extent')
    if not 0<mask<FULL or len(q_buffer)!=32*N or len(contexts)!=N or type(context_count)is not int or context_count<1 or type(chunk_events)is not int or chunk_events<1:raise ValueError('actual source odds moment extent')
    S=1<<k;r=6*context_count
    physical.admit(8*r);W.charge(1,r,'actual odds moment payload')
    H=np.zeros((6,context_count),dtype=np.int64);Y=np.frombuffer(raw,dtype=np.uint8);L=np.array([(mask>>y)&1 for y in range(256)],dtype=np.int64)
    for a in range(0,N,chunk_events):
        b=min(N,a+chunk_events);n=b-a;physical.admit(8*32*n)
        W.charge(n,r+32*n,'actual packed old residual odds moments')
        c=np.asarray(contexts[a:b],dtype=np.int64);z=L[Y[a:b]]
        if np.any(c<0)or np.any(c>=context_count):raise ValueError('actual prebyte context')
        l=grid_r32(q_buffer,a,b,k);h=grid_r32(q_buffer,a,b,k,upper=True)
        if np.any(l>h):raise ValueError('actual directed old masses')
        # Exact extrema of q(1-q) on a closed grid interval.
        x=l*(S-l);y=h*(S-h)
        v0=np.minimum(x,y)//S
        v1=(np.where((l<=S//2)&(h>=S//2),(S//2)*(S//2),np.maximum(x,y))+S-1)//S
        np.add.at(H[0],c,1);np.add.at(H[1],c,z)
        np.add.at(H[2],c,l);np.add.at(H[3],c,h)
        np.add.at(H[4],c,v0);np.add.at(H[5],c,v1)
    if int(H[0].sum())!=N:raise ArithmeticError('actual complete source odds extent')
    A=tuple(OddsMoments(int(n),int(j)*S-int(qh),int(j)*S-int(ql),int(vl),int(vh),S)for n,j,ql,qh,vl,vh in H.T)
    return A,dict(events=N,contexts=context_count,precision=k,retained_integer_records=r)

def pooled_rate_proposals(moments,field_bits,bits,W,*,widths=None):
    """Data-native one-dimensional shared rate library proposals.

    For same-sign robust contrast D>0, V>0, lower score is affine
    in (D,V) for fixed r. Its maximizing r=1+D/V is monotone.
    Sorting context ratios and proposing pooled adjacent blocks
    is a one-dimensional Bregman clustering route. The agglomerative
    hierarchy is priority ONLY; no all-library exclusion. Exact whole
    context tree assignment/actual CP price and decoded score separate.
    Produces all adjacent greedy merge stages, stopping only resource
    cap; every merge introduces one pooled actual-rate proposal.
    """
    from heapq import heappush,heappop
    import itertools
    C=(1<<field_bits)-1;seen={F(1)};reason=None;records=0
    # E maps actual rate -> originating context scope/pooled moments;
    # keep only individual/merged rate candidate once.
    E={F(1):None}
    def offer(M,ids,s):
        nonlocal records
        R=M.rate_candidates(field_bits,bits,W,widths=widths)
        for r,l,n in R['offers']:
            if r in seen:continue
            seen.add(r);E[r]=(ids,l,n,s);records+=1;W.charge(1,records,'actual pooled odds rate library')
    try:
        for s in(1,-1):
            V=[]
            for i,x in enumerate(moments):
                q=x if s==1 else x.flip()
                if q.D0>0:
                    # Source ratio ordering is exact, not float.
                    key=(1,F(0))if not q.V1 else(0,F(q.D0,q.V1))
                    V.append((key,i,x))
            V.sort();n=len(V)
            if not n:continue
            # Linked live adjacent blocks; ids stored only as min/max
            # indices in this sorted source list, not copied per stage.
            B={i:(x,(i,i+1))for i,(_,_,x)in enumerate(V)};L={i:i-1 for i in B};R={i:i+1 for i in B};R[n-1]=-1
            heap=[]
            def peak(x):
                q=x.proposal(s)
                r=F(C)if q is None else min(F(C),q)
                return x.bound(r if s==1 else 1/r,bits,'lower')
            def edge(i):
                j=R.get(i,-1)
                if i not in B or j not in B:return
                a,A=B[i];b,Z=B[j]
                # Directed lower peak loss is a PRIORITY proxy; it
                # is not a mathematical exclusion or unique order.
                d=peak(a)+peak(b)-peak(a+b)
                heappush(heap,(d,i,j,A,Z))
            for i in B:offer(B[i][0],(s,*B[i][1]),s);edge(i)
            while heap:
                _,i,j,A,Z=heappop(heap)
                if i not in B or j not in B or B[i][1]!=A or B[j][1]!=Z or R[i]!=j:continue
                a,_=B[i];b,_=B[j];q=a+b;B[i]=(q,(A[0],Z[1]));del B[j]
                k=R[j];R[i]=k
                if k>=0:L[k]=i
                offer(q,(s,A[0],Z[1]),s);edge(L[i]);edge(i)
                W.charge(1,len(B)+len(heap)+records,'actual pooled odds adjacent merge')
    except (Refused,MemoryError)as e:reason=type(e).__name__+': '+str(e)
    return dict(rates=tuple(E),provenance=E,reason=reason,scope='adjacent pooled lower-objective proposal hierarchy, not global tree/library optimum')

