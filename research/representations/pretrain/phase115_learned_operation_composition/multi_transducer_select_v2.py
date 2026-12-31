"""Finite shared byte-map acquisition from directed raw event signatures.

Source ledger: each match needs a functional set of changed pairs R and
forbids changing any observed unchanged byte; arm available iff some selected
changed source occurs in full donor. Strict final censor may have R=empty;
its unseen full\forbid sources provide wildcard activation witnesses.

Every improving fixed-rate sparse map has a no-dearer raw representative in
compatible unions of R sets and strict-only activation sources: retain required
pairs for all its matched terms and one activation witness for each otherwise
inactive matched term. Remove all other edits, preserving every old matching
arc, possibly adding matches, lowering unavailable denominators and physical
record count. Activation-only target values may be arbitrary nonidentity;
old matched terms do not constrain those values. This is whole positive raw
law dominance on FIT, not future semantic equivalence.

Generator completeness is separated from numerical rate proposal. Only
exact Doob WIS upper and actual minimum wire price can exclude raw maps;
nonpositive derivative, FP root/refusal, time/caps merely defer. A directed
finite WIS lower for final selected schedule optionally certifies proposal;
full exact decoded raw replay remains acceptance authority.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from heapq import heappush,heappop
from math import log2,isfinite
from time import perf_counter
import numpy as np

ONE=1<<63
U64=(1<<64)-1

def changed(pairs):return sum(1<<a for a,b in pairs)
def canonical(pairs):
    p=tuple(sorted((int(a),int(b))for a,b in pairs))
    if len({a for a,b in p})!=len(p)or any(not(0<=a<256 and 0<=b<256)or a==b for a,b in p):raise ValueError('functional nonidentity map')
    return p

def bits(mask):
    if mask<0 or mask>>256:raise ValueError('byte mask')
    while mask:
        b=mask&-mask;yield b.bit_length()-1;mask-=b

@dataclass(frozen=True)
class Group:
    req:tuple
    count:int
    upper_bits:int  # exact integer upper on sum positive Doob log gains
    def __post_init__(self):
        object.__setattr__(self,'req',canonical(self.req))
        if min(self.count,self.upper_bits)<0:raise ValueError('group ledger')

@dataclass(frozen=True)
class State:
    pairs:tuple=()
    active:int=0
    def __post_init__(self):
        object.__setattr__(self,'pairs',canonical(self.pairs))
        if self.active<0 or self.active>>256 or changed(self.pairs)&~self.active:raise ValueError('active set')
    def concrete(self):
        p=dict(self.pairs)
        return tuple((a,p.get(a,1 if a==0 else 0))for a in bits(self.active))
    def add(self,req,activation=0):
        p=dict(self.pairs)
        for a,b in req:
            if a in p and p[a]!=b:return None
            p[a]=b
        A=self.active|activation|changed(req)
        return State(tuple(sorted(p.items())),A)

class Generator:
    """Functional-union closure with no arbitrary key cutoff.

    `strict_activation` exact union of full\forbid over req-empty signatures,
    not all observed bytes. `price_floor(k)` actual lower including cheapest
    legal positive rate wire at at least k map rows. `inc` certified paid
    improvement lower in bits (e.g. 0 for incumbent OFF). Group bounds may
    be loose and ignore forbidden/availability; never underestimate.
    Named caps are explicit state count/transitions/deadline, no total RSS.
    """
    def __init__(self,groups,strict_activation,price_floor,inc=0):
        self.G=tuple(groups);self.price_floor=price_floor;self.inc=F(inc);self.strict_activation=strict_activation
        # Dedup required signatures. Empty req alone cannot activate an arm.
        H={};self.counts={}
        for g in self.G:
            if g.req:H[g.req]=H.get(g.req,0)+g.upper_bits;self.counts[g.req]=self.counts.get(g.req,0)+g.count
        self.templates=tuple((p,changed(p),h)for p,h in sorted(H.items(),key=lambda x:(-x[1],len(x[0]),x[0])))+tuple(((),1<<a,0)for a in bits(strict_activation))
        self.all=(1<<len(self.G))-1;self.sources={};self.eq={};self.weights=tuple(g.upper_bits for g in self.G);self.total=sum(self.weights)
        for j,g in enumerate(self.G):
            for a,b in g.req:self.sources[a]=self.sources.get(a,0)|(1<<j);self.eq[a,b]=self.eq.get((a,b),0)|(1<<j)
        self.cache={};self.cache_limit=None
    def possible(self,S):
        X=0
        for a,b in S.pairs:X|=self.sources.get(a,0)&~self.eq.get((a,b),0)
        return self.all&~X
    def bound(self,S):
        # All descendant matches lie among req-compatible groups. Their
        # possibly overlapping positive Doob terms sum upper the WIS.
        p=S.pairs
        if p not in self.cache:
            X=self.possible(S);Y=self.all^X
            def weighted(z):
                t=0
                while z:
                    q=z&-z;t+=self.weights[q.bit_length()-1];z-=q
                return t
            v=weighted(X)if X.bit_count()<=Y.bit_count()else self.total-weighted(Y)
            if self.cache_limit is None or len(self.cache)<self.cache_limit:self.cache[p]=v
        else:v=self.cache[p]
        return v-self.price_floor(max(1,S.active.bit_count()))
    def joint_seeds(self,deadline):
        """Nonexcluding source-derived compatible joint operation offers.

        Independent compatible groups need not traverse each subset before
        their full union. Two source-observed orderings (Doob upper and
        support count) give maximal consistent functional unions. Every offer
        is an actual member of union closure; forbidden/availability and true
        positive score decided only by exact native query/replay.
        """
        K=[(p,A,h)for p,A,h in self.templates if p]
        seen=set()
        for order in (K,sorted(K,key=lambda x:(-self.counts[x[0]],-x[2],len(x[0]),x[0]))):
            S=State();path=[]
            for req,A,_ in order:
                if perf_counter()>=deadline:return
                T=S.add(req,A)
                if T is not None and T!=S:S=T;path.append(S)
            # Full compatible union, without and with unmatched strict-only
            # activation sources, then realistic smaller prefix proposals.
            # More prefixes are explored only until actual source deadline.
            for U in (S,S.add((),self.strict_activation)):
                if U is not None and U.active and U not in seen:
                    seen.add(U);yield U
            for U in reversed(path[:-1]):
                if perf_counter()>=deadline:return
                if U not in seen:seen.add(U);yield U
    def stream(self,deadline,state_cap,transition_cap,score_order=None):
        """Yields concrete candidate maps; callers may do exact native summaries.

        Queue rank is safe paid upper, then actual pair count and explicit
        monotone tie index. A popped state enumerates all templates; its
        canonical last index avoids permutations; same state with earlier
        last dominates later future *search* domains. If a named cap is hit,
        return via `status`, retain root bound for all unresolved branches.
        """
        if min(state_cap,transition_cap)<0:raise ValueError('caps')
        self.cache_limit=state_cap;self.status=dict(complete=False,states=0,transitions=0,pruned=0,duplicate=0,root_upper=self.bound(State()),remaining_structural_upper=self.bound(State()),reason='not started')
        if self.status['root_upper']<=self.inc:self.status.update(complete=True,remaining_structural_upper=self.inc,reason='global bound');return
        if state_cap==0:self.status['reason']='state cap';return
        # Preserve full closure even when a numeric score is deferred.
        Q=[];seen={};serial=0;off=State();seen[off]=0;heappush(Q,(-self.status['root_upper'],0,serial,0,off))
        yielded=set();partial=False;expand=True;self.status['joint_proposals']=0
        for S in self.joint_seeds(deadline):
            if perf_counter()>=deadline:self.status['reason']='deadline in joint proposals';return
            if self.bound(S)<=self.inc:continue
            p=S.concrete()
            if p not in yielded:yielded.add(p);self.status['joint_proposals']+=1;yield p
            if len(yielded)>=state_cap:self.status['reason']='joint proposal cap';return
        while Q:
            if perf_counter()>=deadline:self.status['reason']='deadline';return
            _,_,_,last,S=heappop(Q)
            if seen[S]<last:self.status['duplicate']+=1;continue
            if self.bound(S)<=self.inc:self.status['pruned']+=1;continue
            if S.active:
                p=S.concrete()
                if p not in yielded:yielded.add(p);yield p
            if not expand:continue
            for k in range(last,len(self.templates)):
                if perf_counter()>=deadline:self.status['reason']='deadline';return
                if self.status['transitions']>=transition_cap:self.status['reason']='transition cap';partial=True;expand=False;break
                self.status['transitions']+=1
                req,A,_=self.templates[k];T=S.add(req,A)
                if T is None or T==S:continue
                ll=k+1
                if seen.get(T,len(self.templates)+2)<=ll:self.status['duplicate']+=1;continue
                if self.bound(T)<=self.inc:self.status['pruned']+=1;continue
                if (T not in seen and len(seen)>=state_cap) or len(Q)>=state_cap:self.status['reason']='state/frontier cap';partial=True;continue
                seen[T]=ll;serial+=1;heappush(Q,(-self.bound(T),T.active.bit_count(),serial,ll,T));self.status['states']=len(seen)
        if not partial:self.status.update(complete=True,reason='functional union closure',remaining_structural_upper=self.inc)

# Native R endpoint ABI helpers. Python exact integer logic for safe screening;
# float only for proposal rates and finite WIS ranking.
def me(x):
    if hasattr(x,'m') and hasattr(x,'e'):return int(x.m),int(x.e)
    try:return int(x['m']),int(x['e'])
    except(TypeError,IndexError,ValueError):return tuple(map(int,x))
def endpoint(x):
    """`x` native C endpoint, numpy structured scalar, or pair (m,e)."""
    m,e=me(x)
    if m<0:raise ValueError('positive R')
    return F(m<<e)if e>=0 else F(m,1<<-e)
def ep_float(x):
    m,e=me(x)
    import math
    return math.ldexp(float(m),e)
def eqceil(x):
    m,e=me(x)
    if m==0:return 0
    return max(0,m.bit_length()-1+e+(m&(m-1)!=0))
def terms_side(T,name,side):
    r=T[name][side]
    return np.ldexp(r['m'].astype(np.float64),r['e'])
def next_indices(T):
    s=np.asarray(T['start']);e=np.asarray(T['end'])
    if len(T) and (np.any(e<=s)or np.any(s[1:]<=s[:-1])):raise ValueError('unique sorted matching onset intervals')
    return np.searchsorted(s,e,side='left')
def wis(w,nxt,witness=False):
    n=len(w);D=[0]*(n+1);take=[False]*n if witness else None
    for i in range(n-1,-1,-1):
        z=w[i]+D[int(nxt[i])]
        if z>D[i+1]:D[i]=z
        else:D[i]=D[i+1];continue
        if witness:take[i]=True
    if not witness:return D[0]
    I=[];i=0
    while i<n:
        if take[i]:I.append(i);i=int(nxt[i])
        else:i+=1
    return D[0],tuple(I)
def actual_rates(root):
    """Finite rational approximate rates at actual ULEB widths. No global
    rate search claim; positive boundary offered if nearest rounds to OFF."""
    if not isfinite(root)or root<=0:return ()
    x=F(root);out=set()
    for k in range(1,11):
        lim=min(U64,(1<<(7*k))-1);q=x.limit_denominator(lim)
        if q<=0:q=F(1,lim)
        if q.numerator>lim:
            z=(1/x).limit_denominator(lim);q=1/z if z else F(lim)
        if 0<q.numerator<=U64 and 0<q.denominator<=U64:out.add(q)
    return tuple(sorted(out))
def root_rate(p,r,M,E):
    """One stationary root of the all-term or fixed-WIS-schedule surrogate.
    Exact uniqueness follows H=(λ+b)^2 f' (natural logs) strictly decreases
    when Σp<=M, E>0, b=M/E, a=1/r. FP used only as proposal.
    """
    if not isfinite(M)or not isfinite(E)or M<=0 or E<=0 or not len(p)or np.any(r<=0)or not np.all(np.isfinite(p))or not np.all(np.isfinite(r)):return None
    from scipy.optimize import brentq
    a=1/r;b=M/E
    def h(l):return float(np.dot(p,(l+b)/(l+a)))-M
    if h(0)<=0:return None
    hi=1.
    while h(hi)>0 and hi<U64:hi=min(hi*2.,float(U64))
    if h(hi)>0:return float(U64)
    try:return brentq(h,0.,hi,xtol=np.finfo(np.float64).tiny,rtol=4*np.finfo(np.float64).eps)
    except (ValueError,RuntimeError):return None

@dataclass(frozen=True)
class Summary:
    # Exact Fraction directed aggregate endpoints, supplied by immutable
    # same native prepared FIT ledger. p_i, r_i in terms correspond to it.
    D:tuple
    M:tuple
    E:tuple
    count:int
    cheap_upper:int|None=None
    def __post_init__(self):
        for a in('D','M','E'):
            x=tuple(map(F,getattr(self,a)))
            if len(x)!=2 or not 0<=x[0]<=x[1]:raise ValueError('directed summary')
            object.__setattr__(self,a,x)
        if self.count<0 or self.cheap_upper is not None and self.cheap_upper<0:raise ValueError('count/bound')

def candidate(pairs,S,T,wire,old_bytes,inc=0,deadline=None,certificate=False,wire_length=None):
    """Rate/actual CP proposal on one realized map. `wire(pairs,rate)` must
    return actual portable canonical checkpoint bytes; positive rate fields
    use separate monotone ULEB. `inc` exact certified paid bits lower only.
    """
    # Exact all-rate upper before any numerical proposal or rational search.
    if len(T)!=S.count:raise ValueError('summary/term ABI')
    n=next_indices(T);upper=wis([eqceil(x)for x in T['doob']['hi']],n)
    price=(lambda p,q:len(wire(p,q))) if wire_length is None else wire_length
    basefee=8*(price(pairs,F(1))-old_bytes)
    if upper<=basefee+inc:return dict(status='exact all-odds excluded',upper=upper,minfee=basefee)
    if S.D[0]<=S.E[1]:return dict(status='derivative deferred',upper=upper,minfee=basefee)
    p=terms_side(T,'probability','lo');r=terms_side(T,'ratio','lo')
    try:M=float(S.M[1]);E=float(S.E[1])
    except OverflowError:return dict(status='numeric range deferred',upper=upper,minfee=basefee)
    g=root_rate(p,r,M,E)
    if g is None:return dict(status='numeric root deferred',upper=upper,minfee=basefee)
    best=None;seen=set();trials=0
    def offers(root):
        nonlocal best,trials
        for q in actual_rates(root):
            if q in seen:continue
            if deadline is not None and perf_counter()>=deadline:break
            seen.add(q);trials+=1
            cp=wire(pairs,q) if wire_length is None else None;f=8*((len(cp)if cp is not None else price(pairs,q))-old_bytes);t=float(q);pen=M*np.log1p(t*E/M)/np.log(2)
            w=p*np.log1p(t*r)/np.log(2)
            if not isfinite(float(pen))or not np.all(np.isfinite(w)):continue
            v,I=wis(w,n,True);z=float(v)-pen-f;optimistic=float(w.sum())-pen-f
            row=dict(pairs=pairs,rate=q,wire=cp,fee=f,upper=upper,numeric_wis=z,numeric_all=optimistic,schedule=I,status='proposed')
            if best is None or (row['numeric_wis'],row['numeric_all'])>(best['numeric_wis'],best['numeric_all']):best=row
    offers(g)
    # One supported all-use schedule refinement, not arbitrary rate sweep.
    if best is not None and best['schedule']:
        I=list(best['schedule']);q=root_rate(p[I],r[I],M,E)
        if q is not None:offers(q)
    if best is None:return dict(status='rate/deadline deferred',upper=upper,minfee=basefee)
    best['trials']=trials;best['terms']=len(T)
    if certificate:best['certified_wis']=certify(T,S,best['rate'],best['schedule'],best['fee'])
    return best

def certify(T,S,q,I,fee):
    """Directed exact lower for particular actual nonoverlap schedule.
    Logs evaluated outward on rational rates and native R endpoints. Named
    bit precision from source expected launch count, not a guessed tolerance.
    """
    from memory_read_birth import fast_log_lo,fast_log_hi
    q=F(q);M=S.M[1];E=S.E[1]
    if M<=0 or E<0 or q<=0:raise ValueError('positive ledger')
    old=-1;v=F(0);prec=(64*max(1,int(M)+1)).bit_length()
    for i in I:
        if int(T['start'][i])<old:raise ValueError('overlapping selected intervals')
        old=int(T['end'][i]);p=endpoint(T['probability'][i]['lo']);r=endpoint(T['ratio'][i]['lo'])
        v+=p*fast_log_lo(1+q*r,prec)
    return v-M*fast_log_hi(1+q*E/M,prec)-fee

class CandidateRefusal(Exception):pass

def select(generator,summarize,terms,wire,old_bytes,seconds,state_cap,transition_cap,certify_best=False,wire_length=None):
    """Normal finite candidate selector, true score authority external.
    Candidate list can be any iterable instead of Generator; this helper
    keeps exhaustive structural status separate from numerical proposals.
    """
    t=perf_counter();end=t+seconds;counts={};best=None;uncon=None;bestT=None;bestS=None
    for p in generator.stream(end,state_cap,transition_cap):
        if perf_counter()>=end:break
        try:S=summarize(p)
        except CandidateRefusal:counts['summary refused']=counts.get('summary refused',0)+1;continue
        if S.cheap_upper is not None and S.cheap_upper<=generator.price_floor(len(p))+generator.inc:counts['exact concrete group upper']=counts.get('exact concrete group upper',0)+1;continue
        if S.count==0:counts['no matched (exact)'] = counts.get('no matched (exact)',0)+1;continue
        # Nonpositive derivative is *not* an exclusion. Avoid expensive
        # term materialization in this proposal lane only.
        if S.D[0]<=S.E[1]:counts['derivative deferred']=counts.get('derivative deferred',0)+1;continue
        try:T=terms(p)
        except CandidateRefusal:counts['term cap refused']=counts.get('term cap refused',0)+1;continue
        r=candidate(p,S,T,wire,old_bytes,generator.inc,end,wire_length=wire_length);key=r['status'];counts[key]=counts.get(key,0)+1
        if key!='proposed':continue
        if best is None or (r['numeric_wis'],r['numeric_all'])>(best['numeric_wis'],best['numeric_all']):best=r;bestT=T.copy()if certify_best else None;bestS=S
        if uncon is None or r['numeric_all']>uncon['numeric_all']:uncon=r
    if best is not None and certify_best:best['certified_wis']=certify(bestT,bestS,best['rate'],best['schedule'],best['fee'])
    if wire_length is not None:
        for R in (best,uncon):
            if R is not None and R['wire'] is None:
                R['wire']=wire(R['pairs'],R['rate']);assert len(R['wire'])==wire_length(R['pairs'],R['rate']) and 8*(len(R['wire'])-old_bytes)==R['fee']
    return dict(best=best,unconstrained=uncon,counts=counts,generator=generator.status,seconds=perf_counter()-t,scope='finite structural generator; numerical rate offers, derivative deferrals unresolved, full exact decoded raw replay required')
