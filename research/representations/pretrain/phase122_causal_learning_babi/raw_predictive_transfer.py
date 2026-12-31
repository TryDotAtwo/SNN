"""Population support/transport and exact observable memory quotient.
Finite observable future partitions only unless caller supplies a
complete separating-test certificate. No hidden operation/state labels.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict

def prob(x):
    q=tuple(map(F,x))
    if not q or any(v<0 for v in q)or sum(q)!=1:raise ValueError("proper finite raw partition")
    return q
@dataclass(frozen=True)
class Context:
    ident:object
    source:F
    target:F
    local:object
    state:object
    P:tuple|None # source future partition law; None outside support
    T:tuple|None # actual target conditional law, not single gold
    def __post_init__(self):
        m,n=F(self.source),F(self.target)
        if m<0 or n<0 or m and self.P is None:raise ValueError("source cut support")
        object.__setattr__(self,'source',m);object.__setattr__(self,'target',n)
        if self.P is not None:object.__setattr__(self,'P',prob(self.P))
        if self.T is not None:object.__setattr__(self,'T',prob(self.T))

def mix(C,key,weight,law):
    mass=defaultdict(F);A={}
    for x in C:
        q=weight(x)
        if not q:continue
        k=key(x);p=law(x)
        if p is None:raise ValueError("unidentified conditional law")
        if k not in A:A[k]=[F(0)]*len(p)
        if len(A[k])!=len(p):raise ValueError("same observable partition")
        mass[k]+=q
        for i,y in enumerate(p):A[k][i]+=q*y
    return {k:tuple(y/mass[k]for y in p)for k,p in A.items()}
def kl(p,q,log,bits):
    """Exact signed directed log callback log(q,bits)->integer ticks,
    q positive rational; None denotes infinite mismatch."""
    if len(p)!=len(q):raise ValueError("same observable partition")
    a=b=F(0)
    for u,v in zip(p,q):
        if not u:continue
        if not v:return None
        l,h=log(u/v,bits);a+=u*l;b+=u*h
    return max(F(0),a),max(F(0),b)
def weighted_loss(C,key,weight,law,predict,log,bits):
    a=b=F(0)
    for x in C:
        m=weight(x)
        if not m:continue
        p=law(x);q=predict.get(key(x))
        if p is None or q is None:return None
        z=kl(p,q,log,bits)
        if z is None:return None
        l,h=z;a+=m*l;b+=m*h
    return a,b

class Transfer:
    """Source-optimal memory/target-optimal memory separately.
    Context weights and conditionals are actual population premises,
    not empirical singleton labels masquerading as probabilities."""
    def __init__(self,C,*,same_conditionals=False):
        self.C=tuple(C)
        if not self.C or len({x.ident for x in self.C})!=len(self.C)or sum(x.source for x in self.C)!=1 or sum(x.target for x in self.C)!=1:raise ValueError("source/target cut laws")
        n={len(p)for x in self.C for p in (x.P,x.T)if p is not None}
        if len(n)!=1:raise ValueError("same observable future partition")
        self.assumed=bool(same_conditionals)
        self.unsupported=tuple(x.ident for x in self.C if x.target and not x.source)
        self.conditional_disagreements=tuple(x.ident for x in self.C if x.target and x.source and x.T is not None and x.P!=x.T)
        self.unknown_target=tuple(x.ident for x in self.C if x.target and x.T is None and not(same_conditionals and x.source))
        self.Cmax=None if self.unsupported else max((x.target/x.source for x in self.C if x.target),default=F(0))
        self.same=(not self.unsupported and not self.conditional_disagreements and not self.unknown_target and all(x.T==x.P or same_conditionals for x in self.C if x.target))
        key=lambda x:(x.local,x.state)
        self.source=mix(self.C,key,lambda x:x.source,lambda x:x.P)
        self.base=mix(self.C,lambda x:x.local,lambda x:x.source,lambda x:x.P)
        self.target=None if self.unknown_target else mix(self.C,key,lambda x:x.target,self.target_law)
    def target_law(self,x):return x.T if x.T is not None else x.P if self.assumed and x.source else None
    def safe_source(self):return all(x.P==self.source[x.local,x.state]for x in self.C if x.source)
    def safe_target(self):return None if self.unknown_target else all(self.target_law(x)==self.target[x.local,x.state]for x in self.C if x.target)
    def audit(self,log,bits):
        C=self.C;key=lambda x:(x.local,x.state);src=lambda x:x.source;tar=lambda x:x.target;P=lambda x:x.P;T=self.target_law
        old=weighted_loss(C,lambda x:x.local,src,P,self.base,log,bits);new=weighted_loss(C,key,src,P,self.source,log,bits)
        R=dict(scope='finite observable partition population',source_residual_ticks=new,source_local_residual_ticks=old,
            source_memory_gain_ticks=(old[0]-new[1],old[1]-new[0]),source_exact_quotient=self.safe_source(),target_exact_quotient=self.safe_target(),
            source_support_violations=self.unsupported,target_conditional_disagreements=self.conditional_disagreements,
            unknown_target_conditionals=self.unknown_target,density_ratio=self.Cmax,same_conditionals=self.same)
        if self.same:R['transport_upper_ticks']=self.Cmax*new[1]
        if self.target is not None:
            I=weighted_loss(C,key,tar,T,self.target,log,bits)
            # Shift between target/source optimal compressed laws
            J=weighted_loss(C,key,tar,lambda x:self.target[key(x)],self.source,log,bits)
            L=weighted_loss(C,key,tar,T,self.source,log,bits)
            R.update(target_lost_information_ticks=I,target_mixture_shift_ticks=J,target_source_predictor_loss_ticks=L)
            if I is not None and J is not None and L is not None:
                if max(L[0],I[0]+J[0])>min(L[1],I[1]+J[1]):raise RuntimeError("transport KL decomposition")
        return R

def conflicts(profiles):
    """Observable incompatibility of raw history vertices, only
    when same candidate assigns both positive support. May be
    nontransitive compatibility; do not union-find its complement."""
    profiles={h:tuple(None if q is None else tuple(map(F,q))for q in v)for h,v in profiles.items()};H=tuple(profiles);N={len(v)for v in profiles.values()}
    if len(N)!=1:raise ValueError("same finite candidate domain")
    return tuple((h,k)for i,h in enumerate(H)for k in H[i+1:]if any(a is not None and b is not None and a!=b for a,b in zip(profiles[h],profiles[k])))
def exact_partition(profiles,steps,*,complete_basis=False):
    """Conservative common support-mask + exact prediction vector
    quotient. Caller supplies actual finite raw reachability closure
    and certified complete future test basis for full predictive claim.
    steps contains all supported raw transitions of representative
    histories over union candidate supports, not just sampled edges."""
    P={};at={};G={}
    if set(profiles)!=set(steps)or len({len(v)for v in profiles.values()})>1:raise ValueError("actual represented histories")
    for h,row in profiles.items():
        key=tuple(None if q is None else tuple(map(F,q))for q in row)
        if key not in at:at[key]=len(at)
        P[h]=at[key]
    for h,S in steps.items():
        if any(k not in P for k in S.values()):raise ValueError("actual enclosure of reachable transitions")
        q=tuple(sorted((a,P[k])for a,k in S.items()));i=P[h]
        if i in G and G[i]!=q:raise ValueError("not stable union-support right congruence")
        G[i]=q
    return dict(class_of=P,transitions=G,classes=len(G),fixed_width_bits=(len(G)-1).bit_length()if G else 0,
        scope='caller-certified full future basis and reachability'if complete_basis else'finite observed test vectors only')
def verify_common_partition(profiles,steps,classes):
    """A proposed smaller static coloring must satisfy all actual
    same-model cared conflicts AND common observable successor
    consistency; disjoint care never excuses conflicting updates.
    Unknown/omitted successors need caller-certified completion."""
    if set(profiles)!=set(steps)or set(profiles)!=set(classes):raise ValueError("actual represented histories")
    for h,k in conflicts(profiles):
        if classes[h]==classes[k]:return False
    D={}
    for h,S in steps.items():
        for a,k in S.items():
            if k not in classes:raise ValueError("actual reachability enclosure")
            q=classes[h],a;v=classes[k]
            if q in D and D[q]!=v:return False
            D[q]=v
    return True

