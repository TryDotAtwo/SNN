"""Data-native shared public remote odds operation library from ACTUAL
corrected-old-law D,V moment cells. Arbitrary causal provider alternatives,
actual inherited old context tree and actual complete CP callback. No fixed
lag/rate family, no raw/query/replay. All-use analytic moment lower is a
true raw log-likelihood bound for this *public* proper odds law; actual
decoded full source replay remains acceptance authority.

Finite codebook proposals are not exhaustive arbitrary operation tables;
all-rate context/provider relaxation is safe where declared.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from math import prod
from broad_public_odds import OddsMoments,rate_wire
from predictive_state_operations import Refused,ticks
from remote_shared_library import inherited_dp,packed_gap
from pim_gate_select import pred,succ
from morphology_raw_prequential import ln2_ticks
from causal_native_package import u,blob

def floor(x):return x.numerator//x.denominator
def ceil(x):return -floor(-x)

@dataclass(frozen=True)
class Family:
    context:int
    provider:object
    rows:tuple # actual disjoint public argument strata, all-use
    interface:object=None
    def __post_init__(self):
        R=tuple(self.rows)
        if type(self.context)is not int or self.context<0 or not R or any(not isinstance(x,OddsMoments)for x in R)or len({x.scale for x in R})!=1:raise ValueError('actual remote odds family')
        object.__setattr__(self,'rows',R)
    @property
    def n(self):return sum(x.N for x in self.rows)
    def pooled(self,b,context):
        if self.provider!=b.provider or self.interface!=b.interface or len(self.rows)!=len(b.rows):raise ValueError('actual compatible public remote strata')
        return Family(context,self.provider,tuple(a+c for a,c in zip(self.rows,b.rows)),self.interface)
    def bound(self,rates,bits,side):
        if len(rates)!=len(self.rows):raise ValueError('actual proper shared row arity')
        return sum(x.bound(r,bits,side)for x,r in zip(self.rows,rates))
    def upper(self,cap,bits):return sum(x.upper(cap,bits)for x in self.rows)

@dataclass(frozen=True)
class Label:
    provider:object
    rates:tuple
    interface:object=None
    def __post_init__(self):
        R=tuple(map(F,self.rates))
        if not R or min(R)<=0:raise ValueError('actual strict positive public odds table')
        object.__setattr__(self,'rates',R)
    @property
    def neutral(self):return all(x==1 for x in self.rates)
    def rate_wire(self):return b''.join(blob(rate_wire(r))for r in self.rates)

def tree_pool(Fams,parent,W,records):
    P=tuple(parent);E=[{}for _ in P];used=0
    if not P or P[0]!=0 or any(not 0<=p<i for i,p in enumerate(P[1:],1)):raise ValueError('actual old leaf ancestor tree')
    for f in Fams:
        k=f.provider,f.interface,len(f.rows)
        if not 0<=f.context<len(P)or k in E[f.context]:raise ValueError('actual unique context/provider hard-cell inventory')
        if used>=records:raise Refused('actual odds pooled family named cap')
        E[f.context][k]=f;used+=1
    for i in range(len(P)-1,-1,-1):
        for f in E[i].values():yield f
        if i==0:break
        D=E[P[i]]
        for k,f in E[i].items():
            if k not in D:
                if used>=records:raise Refused('actual odds pooled family named cap')
                D[k]=Family(P[i],f.provider,f.rows,f.interface);used+=1
            else:D[k]=D[k].pooled(f,P[i])
            W.charge(1,used,'actual hard odds provider subtree pooling')
        used-=len(E[i]);E[i].clear()

def lower_peak(M,sign,r,bits,upper=False):
    """Directed continuous optimum of the IMPLEMENTED robust lower
    function, needed for physical proposal precision stopping only."""
    Q=M if sign==1 else M.flip();r=F(r)
    D=F(Q.D0,Q.scale);V=F(Q.V1,Q.scale)
    c=D+V;k=bits+(Q.N+1).bit_length()+max(r.numerator.bit_length(),r.denominator.bit_length())
    S=1<<k;l,h=ticks(r,k);a,b=ln2_ticks(k)
    x=c*F(h if (c>=0)==upper else l,S)-V*(r-1)*F(S,b if upper else a)
    return ceil(x*(1<<bits))if upper else floor(x*(1<<bits))

def scalar_frontier(M,field_bits,bits,W,*,max_width=None):
    """Actual source-derived row proposal Pareto by primitive ticket
    byte width. Each sign's lower envelope has exact maximizer
    r*=1+D_lo/V_hi, or physical cap. Rational closest feasible
    neighbors by actual ULEB rectangles, no integer enumeration.

    Stop priority when witnessed lower objective is within ONE
    physical byte of continuous robust lower maximum; wider rates
    remain unresolved under shared code or true raw objective.
    """
    if field_bits<1:raise ValueError('actual field cap')
    C=(1<<field_bits)-1;w=(field_bits+6)//7;B=2*w if max_width is None else min(2*w,max_width)
    if B<2:raise ValueError('actual two positive ticket fields')
    E={F(1):(0,2)};S=1<<bits;done=True
    for sign in(1,-1):
        q=M.proposal(sign)
        if q==1:continue
        q=F(C)if q is None else min(F(C),q)
        U=lower_peak(M,sign,q,bits,True);best=0;closed=False
        for n in range(2,B+1):
            for a in range(max(1,n-w),min(w,n-1)+1):
                A=(1<<min(field_bits,7*a))-1;D=(1<<min(field_bits,7*(n-a)))-1
                for r in (pred(q,A,D,W),succ(q,A,D,W),F(A)):
                    if r is None or r<1 or r.numerator>A or r.denominator>D:continue
                    r=r if sign==1 else 1/r
                    if r not in E:E[r]=(M.bound(r,bits,'lower'),len(rate_wire(r)));W.charge(1,len(E),'actual shared hard odds scalar neighbor')
                    best=max(best,E[r][0])
            if U-best<=8*S:closed=True;break
        done=done and closed
    # Actual source best lower per width, retaining neutral.
    A={}
    for r,(z,w)in E.items():
        if w not in A or (z,-abs(r-1),r)>(A[w][0],-abs(A[w][1]-1),A[w][1]):A[w]=(z,r)
    return tuple(sorted((r,z,w)for w,(z,r)in A.items()))+((F(1),0,2),),done

def prototypes(fam,field_bits,bits,W,*,max_width=None):
    """Coupled table prototypes across arbitrary actual public strata:
    each physical width jointly picks strongest per-row lower
    from actual scalar frontier. Shares equal rate values in codec.
    No enumerate Cartesian all integer tickets. Actual table codec
    prices row definitions/refs after context allocation.
    """
    R=[scalar_frontier(x,field_bits,bits,W,max_width=max_width)[0]for x in fam.rows]
    widths=sorted(set(w for A in R for r,z,w in A));seen=set()
    for w in widths:
        q=tuple(max(((z,r,-v)for r,z,v in A if v<=w),default=(0,F(1),-2))[1]for A in R)
        if all(r==1 for r in q)or q in seen:continue
        seen.add(q);yield Label(fam.provider,q,fam.interface)

def menu(families,parent,field_bits,bits,W,*,pool_records,max_width=None,priority_floor=None):
    """Data-born shared operation bank candidates via actual pooled
    old causal hierarchy/provider recipes. priority_floor is an
    explicit caller triage, never a structural true exclusion here.
    """
    E={};seen=made=deferred=0;reason=None;C=(1<<field_bits)-1
    try:
        for F0 in tree_pool(families,parent,W,pool_records):
            if not F0.n:continue
            seen+=1
            if priority_floor is not None and F0.upper(C,bits)<=priority_floor:
                deferred+=1;continue
            for q in prototypes(F0,field_bits,bits,W,max_width=max_width):
                if q not in E:E[q]=(F0.context,F0.n);made+=1;W.charge(1,len(E),'actual shared hard odds operation table')
    except (Refused,MemoryError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    return tuple(E),dict(pooled=seen,proposed=made,priority_deferred=deferred,reason=reason,scope='finite shared row table proposal menu')

class Panel:
    """Actual exclusive target context × provider family inventory.
    Each provider recipe uses its actual complete causal semantics.
    Provider absent means neutral ONLY if caller explicitly sets
    missing_neutral and actual CP has this fallback.
    """
    def __init__(self,families,parent,W,bits,field_bits,*,missing_neutral=False):
        self.parent=tuple(parent);self.W=W;self.bits=bits;self.S=1<<bits;self.C=(1<<field_bits)-1
        self.N=len(self.parent);self.missing_neutral=missing_neutral;self.F={};self.by=defaultdict(dict)
        for f in families:
            k=f.context,f.provider,f.interface
            if k in self.F or not 0<=f.context<self.N:raise ValueError('actual unique hard odds family')
            self.F[k]=f;self.by[f.provider,f.interface][f.context]=f
            W.charge(1,len(self.F),'actual hard odds source family index')
        self._upper=None
    def all_rate_upper(self):
        """True safe arbitrary independent row odds per actual
        context/provider, one provider per exclusive context,
        relaxing sharing/code. No rate-grid or Jensen assumption.
        Caller certifies family covers all actual intended provider
        alternatives; other recipes remain unresolved.
        """
        if self._upper is not None:return self._upper
        U=[0]*self.N
        for (i,p,k),f in self.F.items():
            U[i]=max(U[i],f.upper(self.C,self.bits));self.W.charge(1,len(self.F),'actual all-rate provider relaxation')
        self._upper=sum(U);return self._upper
    def column(self,label,side='lower'):
        if label is None:return (0,)*self.N
        D=self.by[label.provider,label.interface];A=[0 if self.missing_neutral else None]*self.N
        for i,f in D.items():
            if len(f.rows)!=len(label.rates):raise ValueError('actual compatible shared table arity')
            A[i]=f.bound(label.rates,self.bits,side);self.W.charge(1,len(self.F)+len(A),'actual all-use shared hard odds table score')
        return tuple(A)
    def allocate(self,labels,build,old_bytes,*,tariff=None,override_allowed=None,root_label=None):
        """Fixed actual finite label bank. Off label0 mandatory.
        Additive packed physical priority exact, then complete
        canonical actual CP build/fee. Source all-use lower and upper
        recompute chosen exclusive labels (public proper law).
        """
        labels=(None,*tuple(labels))
        if len(set(labels))!=len(labels):raise ValueError('actual distinct program/argument definitions')
        N=self.N;K=len(labels);W=self.W
        W.charge(N*K,N*K,'actual shared provider score allocation')
        A=tuple(self.column(q)for q in labels)
        B=tuple(tuple(A[k][i]for k in range(K))for i in range(N))
        if tariff is None:
            # Actual explicit fixed-label packed override geometry;
            # priority price, canonical layout may differ.
            t=packed_gap(N,K)['per_override_bits']*self.S;tariff=lambda i,k:t
        R=inherited_dp(self.parent,B,tariff,W,root_label=root_label,override_allowed=override_allowed)
        if R is None:return None
        L=tuple(labels[k]for k in R['labels']);live=tuple(dict.fromkeys(q for q in L if q is not None))
        if not live:return dict(cp=None,paid=(0,0),raw=(0,0),labels=L,live=(),rules=(),dp=R)
        cp=build(labels[R['default']],tuple((i,labels[k])for i,k in R['rules']),live)
        if hasattr(cp,'wire'):cp=cp.wire()
        if type(cp)is not bytes or len(cp)<old_bytes:raise ValueError('actual complete retained-old public control CP')
        lo=hi=events=0
        for i,q in enumerate(L):
            if q is None:continue
            f=self.F.get((i,q.provider,q.interface))
            if f is None:
                if not self.missing_neutral:raise AssertionError('actual missing provider law')
                continue
            lo+=f.bound(q.rates,self.bits,'lower');hi+=f.bound(q.rates,self.bits,'upper');events+=f.n
        fee=8*(len(cp)-old_bytes)*self.S
        return dict(cp=cp,paid=(lo-fee,hi-fee),raw=(lo,hi),fee=fee,events=events,labels=L,live=live,rules=R['rules'],dp=R)
    def fit(self,menu,build,old_bytes,*,threshold=0,tariff=None,override_allowed=None,root_label=None,can_continue=None):
        """One/shared-library column generation, actual CP repriced
        each trial. Every candidate predicts on all selected inherited
        contexts; no standalone-pay pruning. Stop only finite menu
        exhaustion, no strict actual lower improvement, or resource.
        Joint combinations not explored remain unresolved.
        """
        V=tuple(dict.fromkeys(menu));best=None;bestlo=0;live=();trials=0;reason=None;epochs=0
        U=self.all_rate_upper()
        if U<=threshold:return dict(best=None,global_raw_upper=U,reason='certified relaxed raw upper',trials=0)
        try:
            while True:
                epoch=None;lo=bestlo
                for q in V:
                    if q in live:continue
                    if can_continue is not None and not can_continue():raise Refused('actual independent replay reserve')
                    R=self.allocate((*live,q),build,old_bytes,tariff=tariff,override_allowed=override_allowed,root_label=root_label)
                    trials+=1
                    if R is not None and R['paid'][0]>lo:epoch=R;lo=R['paid'][0]
                if epoch is None:break
                best=epoch;bestlo=lo;live=epoch['live'];epochs+=1
        except (Refused,MemoryError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
        return dict(best=best,global_raw_upper=U,trials=trials,epochs=epochs,reason=reason,scope='actual offered shared column-generation, remaining joint structures/rates unresolved; independent decoded full source replay required')

