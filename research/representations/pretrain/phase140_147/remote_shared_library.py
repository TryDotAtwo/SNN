"""Source-only persistent remote provider/operation proposals from
actual directed neutral moments on the corrected strongest old law.

Each actual disjoint source cell has target mean sum T, remote mean
sum P, product sum C. Reconstruct expected latent binary row counts,
same-hard and static controls, and exact centered covariance
certificate. Shared operation candidates from pooled actual context
tree/provider statistics; inherited multi-label DP O(nodes*labels)
for a fixed paid label bank and additive packed override tariff.
Actual canonical whole CP and full source score are separate.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from role_library_fit import Family,pool,table_programs,evaluate
from role_table_fit import row_value,optimum
from predictive_state_operations import Refused,ticks
from morphology_raw_prequential import ln2_ticks
from causal_native_package import u
from persistent_cold_reward import box,add,sub,mul,floor,ceil

@dataclass(frozen=True)
class Moment:
    n:int
    tl:int;th:int;pl:int;ph:int;cl:int;ch:int
    scale:int
    def __post_init__(self):
        if any(type(z)is not int for z in (self.n,self.tl,self.th,self.pl,self.ph,self.cl,self.ch,self.scale))or self.n<0 or self.scale<1 or not -self.n*self.scale<=self.tl<=self.th<=self.n*self.scale or not -self.n*self.scale<=self.pl<=self.ph<=self.n*self.scale or not -self.n*self.scale**2<=self.cl<=self.ch<=self.n*self.scale**2:raise ValueError('actual directed remote moment cell bounds')
    def __add__(self,x):
        if self.scale!=x.scale:raise ValueError('actual common source mean grid')
        return Moment(self.n+x.n,self.tl+x.tl,self.th+x.th,self.pl+x.pl,self.ph+x.ph,self.cl+x.cl,self.ch+x.ch,self.scale)
    def T(self):return F(self.tl,self.scale),F(self.th,self.scale)
    def P(self):return F(self.pl,self.scale),F(self.ph,self.scale)
    def C(self):return F(self.cl,self.scale**2),F(self.ch,self.scale**2)
    def counts(self,mode='soft',hard=None):
        """Neutral expected target/parent joint cells on actual
        corrected old law, distinct physical roles. Parent index
        0=+sign,1=−sign; target + then −. 'hard' caller supplies
        actual prior *observed* group sign±1, not posterior argmax.
        'static' only target row. 'fair' explicit independent seed.
        Counts integer denominator 4*S² (no floating midpoint).
        """
        S=self.scale;d=4*S*S;N=self.n*S*S;T=(self.tl*S,self.th*S);P=(self.pl*S,self.ph*S);C=(self.cl,self.ch)
        def signed(v,s):return v if s==1 else(-v[1],-v[0])
        def clip(q):return max(0,q[0]),min(self.n*d,q[1])
        if mode=='static':
            a=clip(tuple(2*(N+x)for x in T));b=clip(tuple(2*(N+x)for x in signed(T,-1)));R=[(0,(*a,*b))]
        elif mode=='hard':
            if hard not in(-1,1):raise ValueError('actual observed remote group sign')
            a=clip(tuple(2*(N+x)for x in T));b=clip(tuple(2*(N+x)for x in signed(T,-1)));R=[(0 if hard==1 else 1,(*a,*b))]
        elif mode in('soft','fair'):
            if mode=='fair':P=C=(0,0)
            R=[]
            for i,s in enumerate((1,-1)):
                A=[]
                for t in(1,-1):
                    z=add(add(signed(T,t),signed(P,s)),signed(C,s*t));A.extend(clip((N+z[0],N+z[1])))
                R.append((i,tuple(A)))
        else:raise ValueError('actual neutral row observation mode')
        # True complete expected cell counts sum exactly n. Tighten
        # independent directed bounds by the simplex, no renormalizing.
        A=[(a,b)for _,z in R for a,b in (z[:2],z[2:])]
        if any(a>b for a,b in A)or not sum(a for a,b in A)<=self.n*d<=sum(b for a,b in A):raise ValueError('actual feasible neutral joint count bounds')
        lo=sum(a for a,b in A);hi=sum(b for a,b in A)
        A=[(max(a,self.n*d-hi+b),min(b,self.n*d-lo+a))for a,b in A]
        return d,tuple((j,(*A[2*i],*A[2*i+1]))for i,(j,z)in enumerate(R))
    def centered(self,c,sign=1):
        """Actual fixed coded rational center c, sign chosen in source.
        f(Z)=θ sign (Z−c)/2. D and second moment V of X sign(Z−c)/2.
        Center source midpoint may propose, not represent exact unknown
        mean. No causal target leakage: c is frozen actual CP field.
        """
        c=F(c)
        if not -1<=c<=1 or sign not in(-1,1):raise ValueError('actual proper centered operation')
        D=mul(sub(self.C(),mul(self.T(),(c,c))),(F(sign,2),F(sign,2)))
        V=mul(sub((self.n*(1+c*c),)*2,mul(self.P(),(2*c,2*c))),(F(1,4),F(1,4)))
        return D,(max(F(0),V[0]),min(F(self.n),V[1]))

def merge_counts(A,B):
    D={i:list(z)for i,z in A}
    for i,z in B:
        q=D.setdefault(i,[0]*4)
        for k,v in enumerate(z):q[k]+=v
    return tuple(sorted((i,tuple(z))for i,z in D.items()))

def family(context,provider,cells,*,mode='soft',missing='off',interface=None):
    """cells actual disjoint hard strata (Moment,remote_group_sign
    or None if unavailable). Preceding hard context can be part of
    context ID or separate actual policy. No inferred missing writes.
    """
    if missing not in('off','fair'):raise ValueError('actual missing-provider semantics')
    n=0;D=();d=None;arity=0 if mode=='static' else 1
    for m,s in cells:
        if s is None and missing=='off':continue
        use='fair'if s is None and mode!='static'else mode
        z,Q=m.counts(use,s)
        if d is None:d=z
        elif d!=z:raise ValueError('actual shared count scale')
        n+=m.n;D=merge_counts(D,Q)
    return Family(context,provider,arity,n,1 if d is None else d,D,interface)

def quadratic_lower(D,V,t,bits):
    """True finite neutral-Jensen lower in bits for actual shared
    θ<=1/2 and bounded signed local direction, not a true upper.
    D and V summed over disjoint source sites. No rate grid.
    """
    a=F(t)
    if not 0<=a<=F(1,2):raise ValueError('actual centered positive reserve')
    z=a*F(D[0])-2*a*a*F(V[1])
    k=bits+max(abs(z.numerator).bit_length(),z.denominator.bit_length())
    S=1<<k;l,h=ln2_ticks(k)
    return floor(z*F(S,h if z>=0 else l)*(1<<bits))

def centered_proposal(cells,bits):
    """One actual pooled centered source direction, no per-cell
    parameter code assumed. Actual candidate f± physical row values."""
    A=tuple(cells)
    if not A:return None
    Q=A[0]
    for x in A[1:]:Q=Q+x
    if not Q.n:return None
    # Fixed rational midpoint proposal from actual source enclosure;
    # exact contrast endpoints, never claim exact mean.
    c=F(Q.pl+Q.ph,2*Q.scale*Q.n)
    best=None
    for s in(1,-1):
        D,V=Q.centered(c,s)
        if D[0]<=0 or V[1]<=0:continue
        t=min(F(1,2),D[0]/(4*V[1]));z=quadratic_lower(D,V,t,bits)
        op=(t*s*(1-c)/2,t*s*(-1-c)/2)
        q=(z,op,c,s,t,D,V)
        if best is None or q[0]>best[0]:best=q
    if best is None:return None
    return dict(lower=best[0],table=best[1],center=best[2],sign=best[3],theta=best[4],D=best[5],V=best[6])

def tree_pool(families,parent,W,*,records):
    """Pool actual mutually exclusive leaf counts along old causal
    hierarchy for each actual provider recipe. A recipe must have
    SAME semantics when inherited at every descendant; absent
    explicit family here means no call (or caller supplies fair seed).
    No duplicate context/provider evidence.
    """
    P=tuple(parent);N=len(P)
    if not P or P[0]!=0 or any(type(x)is not int or not 0<=x<i for i,x in enumerate(P[1:],1)):raise ValueError('actual old context tree')
    E=[{}for _ in P];used=0
    for f in families:
        j=f.context;k=f.provider,f.interface,f.n,f.scale
        if type(j)is not int or not 0<=j<N or k in E[j]:raise ValueError('actual unique exclusive context/provider family')
        if used>=records:raise Refused('actual pooled context-provider record cap')
        E[j][k]=f;used+=1
    # Output pooled rows at each node, merge into parent without
    # claiming source contexts independent across alternative levels.
    for j in range(N-1,-1,-1):
        for k,f in E[j].items():yield f
        if not j:break
        D=E[P[j]]
        for k,f in E[j].items():
            q=D.get(k)
            if q is None:
                if used>=records:raise Refused('actual pooled source context/provider cap')
                D[k]=Family(P[j],f.provider,f.n,f.N,f.scale,f.rows,f.interface);used+=1
            else:D[k]=Family(P[j],q.provider,q.n,q.N+f.N,q.scale,merge_counts(q.rows,f.rows),q.interface)
            W.charge(1,used,'actual provider-scope hierarchical source pooling')
        used-=len(E[j]);E[j].clear()

def operation_menu(families,parent,W,bits,field_bits,table_records,*,pool_records):
    """Actual shared conditional operations from every offered pooled
    context/provider. Program payload dedup by exact physical bytes.
    Actual root may use source-derived priority order; any skipped
    families are deferred, NOT excluded true raw likelihood."""
    D={};n=0;reason=None
    try:
        for f in tree_pool(families,parent,W,records=pool_records):
            if not f.N:continue
            n+=1
            for op in table_programs(f.n,f.fractions(),W,bits,field_bits,table_records):
                k=(f.interface,op.wire())
                if k not in D:D[k]=(op,f.context,f.provider);W.charge(1,len(D),'actual shared remote operation proposal')
    except (Refused,MemoryError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    return D,dict(pooled_families=n,actual_operations=len(D),reason=reason)

def inherited_dp(parent,score,tariff,W,*,allowed=None,root_label=None,override_allowed=None):
    """Exact additive fixed-label bank inherited context allocation.

    score[i][k] integer ticks for actual exclusive use of label k at
    leaf i (label includes BOTH operation and provider). tariff(i,k)
    nonnegative charge iff child changes inherited label to k.
    For each child, top two corrected values suffice for all parent
    labels: O(nodes*labels), not K². Label dictionary definitions
    fixed/paid outside; full nonadditive actual code repriced.
    """
    P=tuple(parent);N=len(P);K=len(score[0])if N else 0
    if not N or not K or P[0]!=0 or len(score)!=N or any(len(x)!=K for x in score)or any(not 0<=p<i for i,p in enumerate(P[1:],1)):raise ValueError('actual inherited source label tree')
    A=[list(x)for x in score];choice=[None]*N
    if any(x is not None and type(x)is not int for q in A for x in q):raise ValueError('actual integer source surrogate ticks')
    for i in range(N-1,0,-1):
        if allowed is not None:
            for j in range(K):
                if not allowed(i,j):A[i][j]=None
        if override_allowed is not None and not override_allowed(i):
            candidates=[]
        else:
            candidates=[]
            for k,v in enumerate(A[i]):
                if v is None:continue
                c=tariff(i,k)
                if type(c)is not int or c<0:raise ValueError('actual additive physical override tariff')
                candidates.append((v-c,-k))
        # only highest and second needed (excluding unchanged parent)
        B=[]
        for q in candidates:
            if not B or q>B[0]:B=[q]+B[:1]
            elif len(B)==1 or q>B[1]:B=B[:1]+[q]
        R=[]
        for k,v in enumerate(A[i]):
            z=None if v is None else(v,-k)
            for x in B:
                if -x[1]==k:continue
                if z is None or x>z:z=x
                break
            R.append(-1 if z is None else -z[1])
            p=P[i]
            A[p][k]=None if z is None or A[p][k]is None else A[p][k]+z[0]
        choice[i]=tuple(R);W.charge(K,N*K,'actual shared inherited label DP')
    Q=[(v,-k)for k,v in enumerate(A[0])if v is not None and (root_label is None or k==root_label)and (allowed is None or allowed(0,k))]
    if not Q:return None
    z,k=max(Q);L=[-k]
    for i in range(1,N):
        a=choice[i][L[P[i]]]
        if a<0:raise AssertionError('actual decoded feasible inherited path')
        L.append(a)
    R=tuple((i,k)for i,k in enumerate(L)if i and k!=L[P[i]])
    return dict(value=z,labels=tuple(L),rules=R,default=L[0])

def packed_gap(context_count,label_count):
    """For fixed actual paid binding bank, bitpacked old-ID override
    layout uses ceil(n*wI/8)+ceil(n*wR/8)+ULEB(n). Its additive bit
    tariff differs only by <16 bits of padding plus actual max ULEB
    header growth. Actual canonical layout may be smaller; this gap
    is only for fixed exact packed candidate layout.
    """
    if context_count<1 or label_count<1:raise ValueError('actual fixed context/label inventory')
    return dict(per_override_bits=(context_count-1).bit_length()+(label_count-1).bit_length(),
                padding_header_gap_bits=16+8*(len(u(context_count-1))-1))

