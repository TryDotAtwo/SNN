"""Data-born contextual key directions from full query+answer law.

No arbitrary source color pair or raw entity label enumeration. For
an auxiliary independently-redrawn binary membership gate, common-key
acceptance is even in signed membership contrast. A proper one-sided
answer interpolation on the + class yields an exact mixed first-order
query/answer derivative at neutral; source actual literal answer hit
and old target interval suffice, no unobserved probability oracle.
Actual positive compatible demand witnesses use role-wise inverse
hit/background ratios, not Cartesian tuple enumeration. These seeds
propose new shared contextual contraction programs; exact hard join,
physical CP and independent decoded score are sole authority.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from math import floor,ceil
from types import MappingProxyType
from causal_join_emitter import mul,add
from latent_rule_provenance import Arena
from latent_key_contrast import directions as cold_directions
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused
from context_key_acquire import Compiler,BankOffer


def interval_product(a,b):
    V=tuple(x*y for x in a for y in b);return min(V),max(V)


def prefix_products(v,L):
    Q=[1]
    for x in v:Q.append(mul(Q[-1],x,L))
    R=[None]*len(v);p=1
    for j in range(len(v)-1,-1,-1):R[j]=mul(Q[j],p,L);p=mul(p,v[j],L)
    return Q[-1],tuple(R)


@dataclass(frozen=True)
class Evidence:
    owner:object
    base:object # cell -> directed positive natural coefficient without literal bonus
    literal:object # (cell,actual answer index) -> bonus
    demands:tuple # (actual contextual hyperedge, exact priority, count)
    bits:int
    stats:dict
    def answer_map(self,j):
        D={};N={};A={};S=1<<self.bits
        for c,(l,h)in self.base.items():
            a,b=self.literal.get((c,j),(0,0));v=(a-h,b-l);A[c]=(F(v[0],S),F(v[1],S))
            if v[0]>0:D[c]=1
            if v[1]<0:N[c]=1
        return D,N,A


def evidence(P,answers,Y,By,alpha):
    """Complete actual source contextual count Panel, exact directed
    proper +class answer-head mixed derivative. At neutral split,
    Hplus=(1-delta)*B+delta*literal(y), Hminus=B. For observed y_i:
    mixed coefficient = alpha/(2*((1-alpha)*p_i*n_i+alpha*h_i))
      * sum_e H'_{role,cell,e} prod_other H_{other,e}
      * (1[y_i=y]/B_i(y_i)-1).
    No bounded anti-literal row or unobserved old answer query assumed.
    """
    if not P.sealed or not P.color.stable or not 0<F(alpha)<1:raise ValueError('actual complete stable contextual source and proper gate')
    A=tuple(answers);J={y:i for i,y in enumerate(A)};Y=tuple(Y);By=tuple(tuple(map(F,q))for q in By);alpha=F(alpha);L=P.L;W=P.W;S=P.S
    if len(Y)!=len(P.frames)or len(By)!=len(Y)or any(y not in J for y in Y)or any(len(q)!=2 or not 0<q[0]<=q[1]<=1 for q in By):raise ValueError('actual complete old conditional source target extent')
    H=Arena(L);B={};G={};D={};stats=Counter()
    def put(T,c,q,n):
        if c not in T:H.add(3);T[c]=[0,0]
        T[c][0]+=floor(n*S*q[0]);T[c][1]+=ceil(n*S*q[1])
    try:
        for i,(f,y,by)in enumerate(zip(P.frames,Y,By)):
            k=f.k;m=len(f.roles);R=[]
            for T in f.roles:
                Q=[0]*k
                for c,V in T.items():
                    W.charge(1+k,kind='actual contextual independent background counts')
                    for j,v in enumerate(V):Q[j]=add(Q[j],v,L)
                R.append(Q)
            Z=[prefix_products(tuple(Q[j]for Q in R),L)for j in range(k)];n=Z[0][0];h=sum(v for v,T in Z[1:])
            if not n:stats['empty']+=f.count;continue
            if not 0<=h<=n:raise AssertionError('actual disjoint complete source inverse maps')
            stats['active']+=f.count
            pre=(alpha/(2*((1-alpha)*f.current[1]*n+alpha*h)),alpha/(2*((1-alpha)*f.current[0]*n+alpha*h)))
            for r,T in enumerate(f.roles):
                for c,V in T.items():
                    W.charge(k,kind='actual all-use proper contextual answer adjoint');z=sum(mul(V[j],Z[j][1][r],L)for j in range(1,k))
                    if not z:continue
                    q=(pre[0]*z,pre[1]*z);put(B,c,q,f.count);put(G,(c,J[y]),(q[0]/by[1],q[1]/by[0]),f.count)
            # Actual best compatible donor-cell tuple for EACH inverse
            # (all choices independent by actual separable recipe).
            # Source local H/N advantage only proposal priority.
            for j in range(1,k):
                C=[];q=F(1)
                for T in f.roles:
                    W.charge(len(T),kind='actual contextual positive demand witness')
                    X=[(F(V[j],V[0]),c)for c,V in T.items()if V[j]]
                    if not X:q=F(0);break
                    v,c=max(X,key=lambda x:(x[0],x[1]));q*=v;C.append(c)
                if not q:continue
                c=frozenset(C);v=max(F(0),q-F(h,n))*f.count
                if c not in D:H.add(3+len(c));D[c]=[F(0),0]
                D[c][0]+=v;D[c][1]+=f.count;stats['witnesses']+=1
        # Actual finite source seed menu: highest local contrast,
        # then coverage, for each observed seed cardinality.
        # No arbitrary top-k count, no completeness/exclusion claim.
        K={}
        for c,(v,n)in D.items():
            k=len(c);T=K.get(k)
            if T is None or (v,n)>(T[1],T[2]):K[k]=(c,v,n)
        R=tuple(sorted(K.values(),key=lambda x:(-x[1],-x[2],len(x[0]),tuple(sorted(x[0])))))
        return Evidence(P,MappingProxyType({c:tuple(v)for c,v in B.items()}),MappingProxyType({c:tuple(v)for c,v in G.items()}),R,P.bits,dict(stats,actual_answer_cells=len(B),actual_demand_sets=len(D),seed_sets=len(R)))
    finally:H.close()


def source_maps(P,E,answer_count,alpha,*,refine=True):
    """Actual raw-likelihood source proposals, not hidden key labels.
    Proper literal answer contrast across all uses and true observed
    positive demands. Optional query-normalization cold direction on
    each seed, preserving earlier exact finite offers on refusal.
    """
    if E.owner is not P or type(answer_count)is not int or answer_count<1:raise ValueError('actual same contextual evidence')
    seeds=[];seen=set();A=Arena(P.L)
    def put(D,kind):
        K=frozenset(c for c,v in D.items()if v)
        if not K or len(K)==len(P.post)or K in seen:return None
        A.add(1+len(K));seen.add(K);seeds.append(K);return ({c:1 for c in K},kind)
    try:
        for j in range(answer_count):
            D,N,_=E.answer_map(j)
            for V,kind in ((D,'proper positive-answer mixed contrast'),(N,'proper negative-answer mixed contrast')):
                z=put(V,kind)
                if z is not None:yield z
        for C,v,n in E.demands:
            z=put({c:1 for c in C},'actual positive compatible contextual demand')
            if z is not None:yield z
        if refine:
            for C in tuple(seeds):
                for D in cold_directions(P,alpha,C):
                    z=put(D,'actual all-use normalized query contrast')
                    if z is not None:yield z
    finally:A.close()


def programs(P,C,Builder,source_directions,*,physical=None,exact=False,modulus=None):
    """Concrete portable contextual operation proposal stream from
    actual source contrasts. One shared physical program if compatible
    across groups; otherwise compile real shared group blocks only
    when exact requested. Cheap first differing typed contractions
    emitted before full desired partition. Actual CP body cap is a
    proposal filter, never unknown family exclusion.
    """
    G=P.graph;Z=Compiler(G,C,Builder,modulus=modulus);seen=set();A=Arena(P.L)
    try:
        for D,kind in source_directions:
            H=Z.demands(P,D);Y=Z.shared(H.values())
            for T in ((Y,)if Y is not None else tuple(H.values())):
                for O in Z.candidate_features(T):
                    M=O.program;groups=tuple((g,tuple(range(len(M.outputs))))for g in sorted(H));cp=M.wire();k=cp,groups
                    if k in seen:continue
                    A.add(1+len(cp)+len(groups));seen.add(k)
                    if physical is not None and len(cp)>physical:continue
                    yield BankOffer(M,groups,MappingProxyType({g:O.labels for g in H}),O.features,dict(O.stats,kind=kind,shared=True))
            if exact:
                O=Z.many(H);cp=O.program.wire();k=cp,O.groups
                if k not in seen:
                    A.add(1+len(cp)+len(O.groups));seen.add(k)
                    if physical is None or len(cp)<=physical:yield BankOffer(O.program,O.groups,O.labels,O.features,dict(O.stats,kind=kind,exact_source_partition=True))
    finally:Z.close();A.close()


@dataclass(frozen=True)
class Screen:
    labels:object
    trial:object
    upper:int
    paid_upper:int
    excluded:bool
    stats:dict


class PartitionScreen:
    """Exact cheap upper before expensive per-class contextual EM.
    Fixed source count chart, actual same declared program output map.
    Reuses one independent base State and canonical global class-equality
    quotient of source maps. Source raw upper identical under physical
    class renaming; full code/row-byte price NEVER reused across gauges.
    """
    def __init__(self,P,By,rate):
        from latent_join_keys import State
        self.P=P;self.By=tuple(tuple(map(F,q))for q in By);self.rate=F(rate);self.S=None;self.A=Arena(P.L);self.cache={};self.cells=tuple(sorted(P.post))
        if len(self.By)!=len(P.frames)or any(len(q)!=2 or not 0<q[0]<=q[1]<=1 for q in self.By):raise ValueError('actual complete old answer extent')
        try:self.S=State(P,rate,fallback='original');self.A.add(len(self.cells));self.stats=Counter()
        except BaseException:self.close();raise
    def close(self):
        if self.S is not None:self.S.close();self.S=None
        self.cache.clear();self.A.close()
    def mapping(self,offer):
        from context_key_acquire import color_id
        H=offer.labels;D={}
        for g,w in self.cells:
            y=H[g][color_id(w)]
            if type(y)is not int or y<0:raise ValueError('actual complete offered source class label')
            if y:D[g,w]=y
        return D
    def screen(self,offer,fee_floor,required=0,*,seconds=None,owner_certified=False):
        """Caller certifies this actual offered expression program has
        exactly the declared output equality map on this source; either
        the audited Compiler proof or complete physical gauge. No
        arbitrary unverified offered label-based exclusion.
        """
        from context_key_pilot import shared_mixture_upper
        if owner_certified is not True or type(fee_floor)is not int:raise ValueError('actual proved same source program classification and physical fee')
        D=self.mapping(offer);I={};key=tuple(I.setdefault(D.get(c,0),len(I))for c in self.cells);P=self.P;J=None;stats={};u0=self.cache.get(key)
        if u0 is None:
            J=self.S.trial(D.items());M={i:(n,h)for i,R,n,h,q in J.changed}
            def rows():
                for i,f in enumerate(P.frames):
                    n,h=M.get(i,self.S.nh[i]);b=self.By[i];u=f.old[1]/f.current[0]if not n else F(h,n)/(f.current[0]*b[0]);yield f.count,(F(1),u)
            U=shared_mixture_upper(rows(),P.bits,P.W,P.L,fee_floor=fee_floor,required=required,seconds=seconds,expected_frames=len(P.frames),complete=True);u0=U.upper;stats=U.stats
            self.A.add(2+len(key));self.cache[key]=u0;self.stats['unique_partitions']+=1
        else:self.stats['alias_partitions']+=1;stats={'route':'same actual source equality partition upper'}
        # The cached certificate may be looser for a formerly expensive
        # candidate (early neutral stop); it remains a valid upper for
        # every later physical gauge, never a false exclusion.
        return Screen(MappingProxyType(D),J,u0,u0-fee_floor,u0-fee_floor<=required,stats)
