"""Source-ready data-supported SQA1 proposals and actual paid decision.

One raw-only moment/operator menu from actual causal preflight. No
gold labels. Sparse actual action occurrence runs, empirical energy
readout proposals (including signed cross directions), same-state
unrestricted categorical and static controls. One admitted corrected
old-target stream for fixed candidate heads; directed ratio bucket
coarsening stays valid. Actual portable CP and independent decoded
native replay required before accepting. No raw/test/run in this file.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd,lcm,isqrt
from collections import Counter
from array import array
from heapq import heappush,heappop
from time import perf_counter
from struct import Struct
from predictive_state_operations import Refused,ticks
from semantic_shared_renewal_io import Unresolved
from pst_memory_bridge import Gate
from role_parametric_operations import Table,fit_all_rates
from role_old_law import Resources,endpoints
from signed_quadratic_observer import Op,rational_vector
from signed_sequence_model import (Structure,FactorHead,TableHead,Tickets,Model,
    base_control,round_signed,grid,identity,charge,dense)

def frac(x):
    if isinstance(x,bool)or not isinstance(x,(int,F)):raise ValueError('actual exact proposal coefficient')
    return F(x)
def ceil(x):return -(-x.numerator//x.denominator)
def matmul(A,B):
    return tuple(tuple(sum((a*b for a,b in zip(r,c)),F(0))for c in zip(*B))for r in A)
def inv(A):
    n=len(A);M=[list(map(F,r))+[F(i==j)for j in range(n)]for i,r in enumerate(A)]
    if any(len(r)!=2*n for r in M):raise ValueError('actual moment basis')
    for i in range(n):
        j=next((k for k in range(i,n)if M[k][i]),None)
        if j is None:raise ValueError('actual singular moment basis')
        M[i],M[j]=M[j],M[i];a=M[i][i];M[i]=[v/a for v in M[i]]
        for j in range(n):
            if j!=i and M[j][i]:
                a=M[j][i];M[j]=[b-a*c for b,c in zip(M[j],M[i])]
    return tuple(tuple(r[n:])for r in M)
def eye(n):return tuple(tuple(F(i==j)for j in range(n))for i in range(n))
def contrast(n):return ((F(1),)*n,)+tuple(tuple(F(int(j==i)-int(j==0))for j in range(n))for i in range(1,n))
def quant_matrix(A,Q,W=None):
    if Q is None:return Op.from_rational(A,W)
    if type(Q)is not int or Q<1:raise ValueError('actual offered coefficient extent')
    m=max(abs(x)for r in A for x in r)
    if not m:return Op.from_rational(A,W)
    z=tuple(tuple(F(round_signed((Q*x/m).numerator,(Q*x/m).denominator))for x in r)for r in A)
    return Op.from_rational(z,W)

def physical_offers(n,state_bits,coefficient_field_bytes,ticket_field_bytes):
    """Resource-derived actual finite representation tiers. The
    caller's allowed per-field byte widths/state packed bits are
    physical contracts, not empirical magic cutoffs. Other grid
    extents/coefficient values remain unresolved."""
    if any(type(x)is not int or x<1 for x in(n,state_bits,coefficient_field_bytes,ticket_field_bytes)):raise ValueError('actual physical offers')
    B=tuple((1<<(w-1))-1 for w in range(2,state_bits//n+1))
    Q=tuple((1<<(7*w-1))-1 for w in range(1,coefficient_field_bytes+1))
    D=tuple((1<<(7*w))-1 for w in range(1,ticket_field_bytes+1))
    return B,Q,D

def moment_structures(actions,H,HA,grid_extents,coefficient_extents,W,*,initials=None):
    """General finite actual rational moment proposal H^-1 H_a.
    Row evolution -> column state transpose. Add I (provisional
    stable identity action; not inferred exact dynamics). Actual
    original/contrast coordinate representations; rounding can
    change semantics, evaluate each. Every provided extent is a
    physically declared offer, no claim all other arithmetic ruled out.
    """
    A=tuple(actions);grid_extents=tuple(grid_extents);coefficient_extents=tuple(coefficient_extents);H=tuple(tuple(map(frac,r))for r in H);n=len(H);Z=inv(H);I=eye(n)
    H0=tuple(tuple(tuple(map(frac,r))for r in M)for M in HA)
    if not n or len(A)!=len(H0)or len(set(A))!=len(A)or any(type(c)is not int or not 0<=c<256 for c in A)or any(len(M)!=n or any(len(r)!=n for r in M)for M in H0):raise ValueError('actual moment action shape')
    T=[]
    for c,M in zip(A,H0):
        X=matmul(Z,M);T.append((c,tuple(tuple(X[j][i]+I[i][j]for j in range(n))for i in range(n))))
    if initials is None:
        # Actual empirical instrument support + each observed basis
        # anchor, unknown initial law not asserted identified.
        initials=(tuple(sum(abs(v)for v in r)for r in H),)+tuple(tuple(F(i==j)for i in range(n))for j in range(n))
    X=tuple(tuple(map(frac,x))for x in initials);seen=set()
    if any(len(x)!=n for x in X):raise ValueError('actual moment initial width')
    for C in dict.fromkeys((I,contrast(n))):
        D=inv(C);M=[(c,matmul(matmul(C,A0),D))for c,A0 in T]
        for q in coefficient_extents:
            B=tuple((c,quant_matrix(a,q,W))for c,a in M)
            for t in X:
                y=rational_vector(tuple(sum((a*b for a,b in zip(r,t)),F(0))for r in C),W)
                for g in grid_extents:
                    charge(W,1,len(seen),'actual_signed_structure_offer')
                    S=Structure.build(g,y,B);z=S.wire()
                    if z not in seen:seen.add(z);yield S

def witness_structures(X,grid_extents,coefficient_extents,W,relative=None):
    """Actual soft preflight Witness with raw count matrices. Optional
    relative interval endpoints are additional exact candidate
    matrices, not midpoint truth or an identification assertion."""
    d=tuple(X.core_counts);n=len(d);H=tuple(tuple(F(d[i]if i==j else 0)for j in range(n))for i in range(n))
    A=tuple(X.actions);grid_extents=tuple(grid_extents);coefficient_extents=tuple(coefficient_extents);seen=set()
    initials=(tuple(map(F,d)),)+eye(n)
    def emit(G,M):
        for S in moment_structures(A,G,M,grid_extents,coefficient_extents,W,initials=initials):
            z=S.wire()
            if z not in seen:seen.add(z);yield S
    yield from emit(H,X.action_counts)
    if relative is not None:
        # Actual directed relative T matrices already H^-1 H_a.
        # Preserve raw instrument prior as actual initial offer.
        I=eye(n)
        for k in (0,1):
            M=tuple(tuple(tuple(frac(x[k])for x in row)for row in T)for T in relative)
            yield from emit(I,M)

class Trajectory:
    """Actual typed finite state run ledger, no per-byte Python
    state or raw copy. Byte find/heap uses only active action
    occurrences; unchanged raw bytes never execute a matrix."""
    def __init__(self,raw,O,S,W,*,run_cap,state_cap):
        if type(raw)is not bytes or len(O)<2 or O[0]or O[-1]!=len(raw)or any(a>b for a,b in zip(O,O[1:]))or type(run_cap)is not int or run_cap<0 or type(state_cap)is not int or not 1<=state_cap<1<<64:raise ValueError('actual finite source/run budget')
        self.raw=raw;self.O=tuple(O);self.S=S;self.states=[];D={};self.ends=array('Q');self.ids=array('Q');self.N=len(raw);self.transitions=0;self.cache={}
        def state(x):
            z=D.get(x)
            if z is None:
                if len(D)>=state_cap:raise Refused('actual reached grid state cap')
                z=len(D);D[x]=z;self.states.append(x)
            return z
        def run(e,z):
            a=self.ends[-1]if self.ends else 0
            if e<=a:return
            if self.ids and self.ids[-1]==z:self.ends[-1]=e;return
            if len(self.ends)>=run_cap:raise Refused('actual action-run record cap')
            charge(W,1,2*len(self.ends)+S.n*len(D),'actual_signed_run')
            self.ends.append(e);self.ids.append(z)
        A=tuple((c,bytes((c,)))for c in S.D)
        for a,b in zip(O,O[1:]):
            if a==b:continue
            x=S.initial;z=state(x);Q=[]
            for c,w in A:
                t=raw.find(w,a,b)
                if t>=0:heappush(Q,(t,c,w))
            while Q:
                t,c,w=heappop(Q);key=z,c;v=self.cache.get(key)
                if v is None:
                    y=S.step(x,c,W);v=state(y);self.cache[key]=v
                self.transitions+=1;charge(W,1,len(self.cache)+2*len(self.ends),'actual_signed_action_occurrence')
                if z!=v:run(t+1,z);z=v;x=self.states[z]
                t=raw.find(w,t+1,b)
                if t>=0:heappush(Q,(t,c,w))
            run(b,z)
        if self.N and(not self.ends or self.ends[-1]!=self.N):raise AssertionError('actual complete source runs')
    @property
    def bytes(self):return self.ends.itemsize*len(self.ends)+self.ids.itemsize*len(self.ids)
    def counts(self,W):
        D=[Counter()for _ in self.states];a=0;v=memoryview(self.raw)
        for e,z in zip(self.ends,self.ids):
            charge(W,e-a,2*len(self.ends)+len(D)*256,'actual state target histogram')
            D[z].update(v[a:e]);a=e
        return tuple(D)
    def cursor(self):return Cursor(self)

class Cursor:
    def __init__(self,T):self.T=T;self.j=0;self.pos=0
    def at(self,i):
        if i!=self.pos or i>=self.T.N:raise ValueError('actual ordered source target extent')
        while i>=self.T.ends[self.j]:self.j+=1
        self.pos+=1;return self.T.ids[self.j]

def ticket_counts(C,extent):
    A={c:frac(v)for c,v in C.items()if v>0}
    if not A:return None
    if extent is None:
        m=1
        for v in A.values():m=lcm(m,v.denominator)
        return Tickets.build((c,int(v*m))for c,v in A.items())
    if type(extent)is not int or extent<1:raise ValueError('actual offered ticket magnitude')
    m=max(A.values());return Tickets.build((c,max(1,int(extent*v/m)))for c,v in A.items())

def winner(C):
    A={c:v for c,v in C.items()if v>0}
    return None if not A else Tickets(((min(A,key=lambda c:(-A[c],c)),1),))

def energy(frame,x):
    a=tuple(sum(v*z for v,z in zip(r,x))**2 for r in frame);s=sum(a)
    return tuple(F(v,s)for v in a)if s else (F(0),)*len(a)

def weighted_counts(T,C,frame,W):
    D=[Counter()for _ in frame]
    for x,A in zip(T.states,C):
        w=energy(frame,x)
        for j,p in enumerate(w):
            if p:
                for c,n in A.items():D[j][c]+=p*n;charge(W,1,len(D)*256,'actual energy lane target counts')
    return tuple(D)

def sqrt_floor(x,bits):
    x=frac(x)
    if x<0 or type(bits)is not int or bits<1:raise ValueError('actual proposal precision')
    q=1<<bits;return F(isqrt((x.numerator*q*q)//x.denominator),q)

def frames(T,C,rotation_denominators,proposal_bits,W):
    """Data-supported signed interaction proposal. Normalized energy
    Gram H_c from actual observed state/target counts. For pair i,j,
    best continuous 2-output assignment direction is principal
    eigenvector of H_c-H_d. Approximate rational Givens angles only
    propose; exact proper source score decides. No all-rotation claim.
    """
    n=T.S.n;I=tuple(tuple(int(i==j)for j in range(n))for i in range(n));yield I
    if not rotation_denominators or n<2:return
    A={}
    for x,D in zip(T.states,C):
        m=sum(z*z for z in x)
        if not m:continue
        for c,k in D.items():
            H=A.setdefault(c,[[F(0)]*n for _ in range(n)])
            for i in range(n):
                for j in range(i,n):
                    H[i][j]+=F(k*x[i]*x[j],m);charge(W,1,len(A)*n*n,'actual signed target Gram')
    seen={I}
    for i in range(n):
        for j in range(i+1,n):
            best=None
            for c,H in A.items():
                for d,G in A.items():
                    a=H[i][i]-G[i][i];b=H[i][j]-G[i][j];z=H[j][j]-G[j][j]
                    root=sqrt_floor((a-z)**2+4*b*b,proposal_bits)
                    v=(a+z+root)/2
                    score=G[i][i]+G[j][j]+v
                    charge(W,1,len(A)*n*n,'actual signed rotation proposal')
                    if best is None or score>best[0]:best=(score,a,b,z,v,c,d)
            if best is None:continue
            _,a,b,z,v,c,d=best
            # If diagonal, coordinate lanes already realize its
            # principal direction; do not fabricate extra rotation.
            if not b:continue
            u,v=b,v-a
            if u<0:u,v=-u,-v
            h=sqrt_floor(u*u+v*v,proposal_bits)
            if not h+u:continue
            t=v/(h+u)
            for cap in rotation_denominators:
                if type(cap)is not int or cap<1:raise ValueError('actual rational rotation offer')
                t0=t.limit_denominator(cap);p,q=t0.denominator,t0.numerator
                if not q:continue
                D=p*p+q*q;x=p*p-q*q;y=2*p*q
                R=[list(D*z for z in r)for r in I];R[i][i]=x;R[i][j]=y;R[j][i]=-y;R[j][j]=x
                V=tuple(tuple(r)for r in R)
                if V not in seen:seen.add(V);yield V

def heads(T,C,ticket_extents,rotation_denominators,proposal_bits,W,table=True):
    """Actual factor decoder empirical and best supported per-lane
    categorical proposals. Table is stronger same-state control.
    No target extent or gold semantic class. Only finite offers."""
    seen=set()
    def admit(H):
        z=H.wire()
        if z not in seen:seen.add(z);return H
    for frame in frames(T,C,rotation_denominators,proposal_bits,W):
        D=weighted_counts(T,C,frame,W)
        for ext in (('winner',)+tuple(ticket_extents)):
            R=tuple(winner(x)if ext=='winner'else ticket_counts(x,ext)for x in D)
            A=tuple((v,r)for v,r in zip(frame,R)if r is not None)
            if not A:continue
            H=admit(FactorHead.build((v for v,r in A),(r for v,r in A)))
            if H is not None:yield H
    if table:
        for ext in (('winner',)+tuple(ticket_extents)):
            A=[]
            for x,D in zip(T.states,C):
                r=winner(D)if ext=='winner'else ticket_counts(D,ext)
                if r is not None:A.append((x,r))
            if A:
                H=admit(TableHead(T.S.n,tuple(sorted(A))))
                if H is not None:yield H

def static_control(old,C,extent):
    D=Counter()
    for x in C:D.update(x)
    r=winner(D)if extent=='winner'else ticket_counts(D,extent)
    if r is None:return None
    return Model(old,Structure.build(1,(1,),()),FactorHead.build(((1,),),(r,)),Gate(1,1))

def exact_static(old,M,T):
    """Actual all-source full-law static collapse only. If active
    semantic rows equal at every observed state, exact same source
    row; physically compare actual CP. Unseen histories not implied."""
    P=None;first=True
    for z in dict.fromkeys(T.ids):
        r=M.H.distribution(T.states[z])
        if first:P=r;first=False
        elif r!=P:return None,False
    if first or P is None:return None,True # no active source readout
    r=ticket_counts(P,None)
    return Model(old,Structure.build(1,(1,),()),FactorHead.build(((1,),),(r,)),M.gate),True

@dataclass(frozen=True)
class Candidate:
    model:Model
    trace:Trajectory
    tag:str

def prepare(old,raw,O,structures,W,*,run_cap,state_cap,ticket_extents,
            rotation_denominators=(),proposal_bits=16,cp_cap=None,raw_upper=None,bits=35):
    """Lazily derive actual candidates from admitted structures.
    Caller keeps only physically affordable simultaneous requests;
    no arbitrary complete grammar claim. Static CP comparison on
    exact observed energy rows, not empirical row similarity.
    """
    seen=set();static_done=False;ticket_extents=tuple(ticket_extents);rotation_denominators=tuple(rotation_denominators)
    for S in structures:
        T=Trajectory(raw,O,S,W,run_cap=run_cap,state_cap=state_cap);C=T.counts(W)
        if not static_done:
            static_done=True
            for e in (('winner',)+tuple(ticket_extents)):
                M=static_control(old,C,e)
                if M is not None and (cp_cap is None or M.prefix_size()+2<=cp_cap)and(raw_upper is None or raw_upper>8*(1<<bits)*(M.prefix_size()+2-len(old))):
                    U=Trajectory(raw,O,M.S,W,run_cap=run_cap,state_cap=state_cap)
                    k=M.S.wire(),M.H.wire()
                    if k not in seen:seen.add(k);yield Candidate(M,U,'actual static mixture control')
        for H in heads(T,C,ticket_extents,rotation_denominators,proposal_bits,W):
            M=Model(old,S,H,Gate(1,1));k=S.wire(),H.wire()
            if k in seen:continue
            seen.add(k);size=M.prefix_size()+2
            if cp_cap is not None and size>cp_cap or raw_upper is not None and raw_upper<=8*(1<<bits)*(size-len(old)):continue
            Z,same=exact_static(old,M,T)
            if same:
                if Z is None:continue
                if Z.prefix_size()<=M.prefix_size():
                    z=Z.S.wire(),Z.H.wire()
                    if z not in seen:
                        seen.add(z);U=Trajectory(raw,O,Z.S,W,run_cap=run_cap,state_cap=state_cap);yield Candidate(Z,U,'exact source static collapse')
                    continue
            yield Candidate(M,T,'same-state table control'if isinstance(H,TableHead)else'signed quadratic energy decoder')

def dyadic_bound(x,bits,upper=False):
    if not x:return F(0)
    n,d=x.numerator,x.denominator;e=n.bit_length()-d.bit_length()
    if (n<d<<e if e>=0 else n<<-e<d):e-=1
    s=bits-1-e
    a,b=(n<<s,d)if s>=0 else(n,d<<-s)
    m=-(-a//b)if upper else a//b
    return F(m,1<<s)if s>=0 else F(m<<-s)

class Profile:
    """Actual ratio interval buckets; coarsening occurs only on named
    retention pressure, never changes candidate law. For rho in
    [L,U], positive gate factor 1+alpha(rho-1) monotone in rho."""
    def __init__(self,precision,cap):
        if type(precision)is not int or precision<1 or type(cap)is not int or cap<1:raise ValueError('actual ratio profile offer')
        self.precision=precision;self.cap=cap;self.D=Counter();self.active=0;self.coarse=False
    @property
    def matched(self):return sum(n for (l,h),n in self.D.items()if h>1)
    def add(self,l,h,n=1):
        if not 0<=l<=h:raise ValueError('actual directed semantic/base ratio')
        if l==h==1:return
        self.active+=n
        if self.coarse:
            if self.D:
                (a,b),k=next(iter(self.D.items()));self.D.clear();self.D[min(a,l),max(b,h)]=k+n
            else:self.D[l,h]=n
            return
        self.D[dyadic_bound(l,self.precision),dyadic_bound(h,self.precision,True)]+=n
        while len(self.D)>self.cap and self.precision>1:
            self.precision-=1;E=Counter()
            for (a,b),v in self.D.items():E[dyadic_bound(a,self.precision),dyadic_bound(b,self.precision,True)]+=v
            self.D=E
        if len(self.D)>self.cap:
            a=min(l for l,h in self.D);b=max(h for l,h in self.D);n=sum(self.D.values());self.D=Counter({(a,b):n});self.coarse=True
    def value(self,alpha,bits,W=None):
        l=h=0
        for (a,b),n in self.D.items():
            charge(W,1,len(self.D),'actual signed gate profile')
            l+=n*ticks(1+alpha*(a-1),bits)[0];h+=n*ticks(1+alpha*(b-1),bits)[1]
        return l,h
    def ceiling(self,bits,W=None):
        z=0
        for (l,h),n in self.D.items():
            charge(W,1,len(self.D),'actual signed all-rate ceiling')
            if h>1:z+=n*ticks(h,bits)[1]
        return z
    def box_upper(self,l,h,bits,W=None):
        z=0
        for (a,b),n in self.D.items():
            charge(W,1,len(self.D),'actual signed gate box')
            z+=n*ticks(1+(h if b>=1 else l)*(b-1),bits)[1]
        return z

def corrected_target(w,c,target,outputs):
    """Directed exact static normalization. Use existing old positive
    endpoint dyadics; ordinary affine box plus global weight range
    bounds are safe (online decoded replay may tighten via simplex).
    No midpoint. Target p lower must be strictly positive."""
    l,h=endpoints(target)
    if not w:return l,h
    a=b=F(1)
    for j,v in w.items():
        x,y=endpoints(outputs[j]);d=v-1
        a+=d*(x if d>=0 else y);b+=d*(y if d>=0 else x)
    v=tuple(w.values())+(F(1),);a=max(a,min(v));b=min(b,max(v))
    if not 0<a<=b:raise Refused('actual corrected target normalization')
    z=w.get(c,F(1));return l*z/b,min(F(1),h*z/a)

def corrected_stream(old,raw,O,lib,W,consume,*,memory,physical_limit,stream_bytes,cache_bytes=0):
    """One existing actual DGR selected-stream pass. Borrowed R32
    target and static singleton buffers consumed synchronously.
    No corrected full array or repeated old observer implied."""
    from dgr_selected_ledger import Schedule,Query,export
    base,w=base_control(old)
    if not w:raise Refused('reuse existing bare DGR full target ledger; static correction query not needed')
    order=tuple(sorted(w));N=len(raw);q=len(order);pos=0;error=None;R32=Struct('<QqQq')
    if not N:return dict(complete=True,events=0)
    def pair(v,i):
        a,b,c,d=R32.unpack_from(v,32*i);return (a,b),(c,d)
    def sink(e0,en,q0,qn,view,target):
        nonlocal pos,error
        try:
            if e0!=pos or q0!=q*e0 or qn!=q*en or len(view)!=32*qn or len(target)!=32*en:raise ValueError('actual complete corrected stream extent')
            for i in range(en):
                t=e0+i;c=raw[t];p=corrected_target(w,c,pair(target,i),{j:pair(view,i*q+k)for k,j in enumerate(order)})
                consume(t,c,p);pos+=1
            return True
        except BaseException as e:error=e;raise
    s=Schedule(raw,O,[Query(masks=tuple(1<<c for c in order))],[(0,N,0)],memory,W.end-perf_counter(),physical_limit=physical_limit)
    if s.plan_masks(0)!=tuple(1<<c for c in order):raise AssertionError('actual static corrected output order')
    R=export(lib,base,raw,O,s,memory,W.end-perf_counter(),full_targets=False,selected_targets=True,
             physical_limit=physical_limit,cache_bytes=cache_bytes,sink=sink,stream_bytes=stream_bytes)
    receipt=dict(R.receipt,corrected_events=pos)
    ok=R.complete and pos==N;R.close()
    if not ok:raise Refused(('actual corrected source/profile partial',str(error),receipt))
    return receipt

def streamed_profiles(old,raw,O,candidates,lib,W,*,memory,physical_limit,
                      stream_bytes,precision,profile_records,cache_bytes=0):
    """One actual corrected stream for pre-fixed heads from raw
    moments. State-ledger option separately retains inverse p
    buckets for arbitrary future readout edits, if resources permit."""
    A=tuple(candidates)
    if any(x.model.old!=old or x.trace.raw is not raw or x.trace.O!=tuple(O)or x.model.S!=x.trace.S for x in A):raise ValueError('actual complete same corrected source')
    P=[Profile(precision,profile_records)for x in A];rows=[];D={}
    for x in A:
        k=id(x.trace)
        if k not in D:D[k]=x.trace.cursor()
        rows.append(tuple(x.model.H.distribution(s,W)for s in x.trace.states))
    ids=tuple(D)
    def consume(t,c,p):
        z={k:D[k].at(t)for k in ids}
        for j,x in enumerate(A):
            r=rows[j][z[id(x.trace)]]
            if r is not None:
                y=r.get(c,F(0));P[j].add(y/p[1],y/p[0])
            charge(W,1,sum(len(x.D)for x in P),'actual shared corrected target profile')
    receipt=corrected_stream(old,raw,O,lib,W,consume,memory=memory,physical_limit=physical_limit,stream_bytes=stream_bytes,cache_bytes=cache_bytes)
    receipt.update(profile_records=tuple(len(x.D)for x in P),profile_precision=tuple(x.precision for x in P))
    return tuple(P),receipt

def packet_profiles(old,raw,O,candidates,packet,W,*,precision,profile_records):
    """Alternative actual retained complete CORRECTED old target
    packet. Caller supplies same immutable source/CP provenance and
    .pair(global_i) exact positive rational endpoints, not old bare
    DGR target packet or old scalar entropy."""
    if packet.cp!=old or packet.raw is not raw or tuple(packet.O)!=tuple(O)or packet.N!=len(raw):raise ValueError('actual corrected packet identity')
    A=tuple(candidates)
    if any(x.model.old!=old or x.trace.raw is not raw or x.trace.O!=tuple(O)or x.model.S!=x.trace.S for x in A):raise ValueError('actual complete same corrected source')
    P=[Profile(precision,profile_records)for x in A]
    C={id(x.trace):x.trace.cursor()for x in A};R=[tuple(x.model.H.distribution(s,W)for s in x.trace.states)for x in A]
    for t,y in enumerate(raw):
        a,b=map(frac,packet.pair(t))
        if not 0<a<=b<=1:raise ValueError('actual corrected target endpoints')
        D={k:v.at(t)for k,v in C.items()}
        for j,x in enumerate(A):
            r=R[j][D[id(x.trace)]]
            if r is not None:
                v=r.get(y,F(0));P[j].add(v/b,v/a)
            charge(W,1,sum(len(p.D)for p in P),'actual retained corrected profile')
    return tuple(P)

def replay(cp,raw,O,R,bits,W):
    """Actual independent decoded SQA reader and complete old prefix
    replay. Native DGR and static correction are real, not source
    target packet approximation."""
    from dataclasses import replace
    M=Model.read(cp);left=min(R.seconds,W.end-perf_counter())
    if left<=0:raise Refused('actual decoded replay wall reserve')
    R=replace(R,seconds=left)
    A=M.reader(R);l=h=0
    try:
        for a,b in zip(O,O[1:]):
            A.reset()
            for i in range(a,b):
                charge(W,1,0,'actual independent decoded signed replay')
                _,(x,y)=A.observe_ratio(raw[i]);l+=ticks(x,bits)[0];h+=ticks(y,bits)[1]
    finally:A.close()
    return l,h

def select(old,raw,O,candidates,profiles,W,*,bits,resources=None,verify=None,incumbent=0,
           cp_cap=None,seed_tickets=(),progress=None):
    """Actual all-positive-rate finite offered heads. Reuse existing
    gate solver's empty default Table accounting constant; no fake
    table bytes in SQA CP. Directed profile buckets may leave
    unresolved optimum. Strict decoded source replay before accept."""
    A=tuple(candidates);P=tuple(profiles)
    if len(A)!=len(P)or bits<2:raise ValueError('actual complete source profile menu')
    best=incumbent;winner=None;U=incumbent;pts=0;complete=True;rank_complete=False;stats=[]
    feeconst=len(Table().wire());scale=1<<bits;off=len(old)
    try:
        rank=[]
        for i,(x,p)in enumerate(zip(A,P)):
            if x.model.old!=old or x.trace.raw is not raw or x.trace.O!=tuple(O)or x.trace.S!=x.model.S:raise ValueError('same actual source candidate')
            f=x.model.prefix_size();v=p.ceiling(bits,W)-8*scale*(f+2-off);U=max(U,v)
            if v>best and(cp_cap is None or f+2<=cp_cap):rank.append((F(v-best,max(1,len(p.D))),i,v))
        rank_complete=True
        for _,i,v in sorted(rank,reverse=True):
            if v<=best:continue
            x=A[i];p=P[i];f=x.model.prefix_size();prefix=x.model.prefix();wc=W.cap
            if wc-W.n<len(raw):raise Refused('actual decoded replay work reserve')
            if wc!=float('inf'):W.cap=wc-len(raw)
            try:
                Q=fit_all_rates({b'':{}},bits,W,off,f-feeconst,lambda T,b,a:prefix+Gate(b,a).wire(),
                                cp_cap,False,best,seed_tickets,{b'':p})
            finally:W.cap=wc
            pts+=Q.points;complete=complete and Q.complete;stats.append((x.tag,Q.lower,Q.upper,Q.complete))
            if Q.cp is None:continue
            if verify is None:
                if resources is None:raise Refused('actual decoded replay resources unavailable')
                l,h=replay(Q.cp,raw,O,resources,bits,W)
            else:l,h=verify(Q.cp,raw,O,bits,W) # actual independent complete decoded scorer contract
            a,b=Q.raw
            if h<a or b<l:raise AssertionError('actual signed profile/decoded replay interval disjoint')
            c=8*scale*(len(Q.cp)-off);z=max(l,a)-c;v=min(h,b)-c
            if z>best:
                best=z;winner=Q.cp
                if progress is not None:progress(winner,dict(paid_lower=z,paid_upper=v,cp_bytes=len(winner),tag=x.tag))
    except (Refused,Unresolved,MemoryError,RecursionError)as e:
        complete=False;stats.append(('resource partial',str(e)or type(e).__name__))
    return winner,dict(paid_lower=best,offered_upper=max(U,best)if rank_complete else None,finite_gate_search_complete=complete,
        points=pts,stats=stats,scope='actual finite offered structure/head menu only; other arithmetic, layouts, readouts and source proposals unresolved')
