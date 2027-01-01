"""Source-only exact structural integer denominator and call geometry
for actual HPR1 hierarchical role-local whole-field grammar.

Actual decoded lens IDs strictly decrease; structural gate/alternative/
leaf selection rows must be proper finite rational rows, fixed for a
whole field (post-field semantic updates). Open fresh byte lengths
unbounded globally; not included in finite structural denominator.
For fixed observed n, geometric private END/continue and old PPM
byte factors separately bounded. No target-derived structural row,
raw source run, or physical low-bit claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from cbl_integer_factors import _mul,_add,_lcm,_ceil_log2,_limbs,_bits

@dataclass(frozen=True)
class Leaf:
    denominator:int # minimal exact latent STRUCTURAL path denominator
    fresh:bool # actual branch can call geometric stopped raw byte law
    token:object # owner actual role/provider row identity
    def __post_init__(self):
        if type(self.denominator)is not int or self.denominator<1 or type(self.fresh)is not bool or self.token is None:raise ValueError("actual proper finite leaf structural factor")
    @classmethod
    def row(cls,probs,fresh_index,L,token,*,owner_certified=False):
        """Actual complete finite proper structural choice (atom
        identities and fresh call as one categorical outcome)."""
        if owner_certified is not True:raise ValueError("actual leaf selection owner")
        P=_row(probs,L)
        if fresh_index is not None and(type(fresh_index)is not int or not 0<=fresh_index<len(P)):raise ValueError("actual fresh structural branch")
        D=1
        for p in P:
            if p:D=_lcm(L,D,p.denominator)
        return cls(D,fresh_index is not None and bool(P[fresh_index]),token)

@dataclass(frozen=True)
class Node:
    denominator:int
    max_gates:int
    max_alternatives:int
    max_leaves:int
    max_fresh_leaves:int
    max_depth:int

def _row(probs,L):
    P=tuple(F(p)if type(p)is int or isinstance(p,F)else _reject()for p in probs)
    if not P or any(not 0<=p<=1 for p in P):raise ValueError("actual complete proper structural row")
    D=1
    for p in P:
        _bits(L,p.numerator);_bits(L,p.denominator)
        if p:D=_lcm(L,D,p.denominator)
    z=0
    for p in P:z=_add(L,z,_mul(L,p.numerator,D//p.denominator))
    if z!=D:raise ValueError("actual complete proper structural row")
    L.charge(len(P));return P
def _reject():raise ValueError("actual exact rational structural probability")
def _seq(L,V):
    D=1;g=a=l=f=d=0
    for q in V:
        D=_mul(L,D,q.denominator);g+=q.max_gates;a+=q.max_alternatives;l+=q.max_leaves;f+=q.max_fresh_leaves;d=max(d,q.max_depth);L.charge()
    return Node(D,g,a,l,f,d)
def _mix(L,P,V):
    if len(P)!=len(V):raise ValueError("actual structural alternatives")
    D=1;g=a=l=f=d=0
    for p,q in zip(P,V):
        if not p:continue
        if q is None:raise ValueError("positive structural branch absent")
        # Minimal latent path denominator from normalized child path
        # numerators gcd1, branch identity distinct.
        z=_mul(L,p.denominator,q.denominator//gcd(p.numerator,q.denominator));D=_lcm(L,D,z)
        g=max(g,q.max_gates);a=max(a,q.max_alternatives);l=max(l,q.max_leaves);f=max(f,q.max_fresh_leaves);d=max(d,q.max_depth)
        L.charge()
    return Node(D,g,a,l,f,d)
def _leaf(q):
    if not isinstance(q,Leaf):raise ValueError("actual complete leaf structural factor")
    return Node(q.denominator,0,0,1,int(q.fresh),0)

class Geometry:
    """Actual fixed-preFIELD structural hierarchy. P.schemas from
    decoded RootProvider (or actual complete root PointBank schemas).
    leaf(sig,kind) owner callback: keep/root old projected row or new
    child typed leaf row; alt(i) actual proper alternatives for lens i;
    root_prob optional actual proper root template selection row.
    All provider choices independent draws CONDITIONAL on fixed public
    prefield state, same physical leaf row for each supplied signature/kind
    and same actual alternative row per lens. If generated value or call
    context changes later structural choice,
    use actual state-conditioned transfer or safe other bound instead.
    """
    def __init__(self,H,P,L,leaf,alt,*,root_prob=None,owner_certified=False):
        if owner_certified is not True:raise ValueError("actual fixed prefield structural selection owner")
        H.bind(P);self.H=H;self.P=P;self.L=L;self.A=Arena(L);self.valid=False;self.lenses=[];self.roots=[];self.root=None
        try:
            schemas=getattr(P,"schemas",None)
            if schemas is None:schemas=tuple(t.signatures for t in P.templates)
            self.A.add(2+len(H.lenses)+len(schemas));cache={};C=Arena(L)
            def get(s,k):
                q=cache.get((s,k))
                if q is None:
                    q=_leaf(leaf(s,k));C.add(3+len(s[1])+_limbs(q.denominator));cache[s,k]=q
                return q
            try:
                for i,r in enumerate(H.lenses):
                    L.charge();t=tuple(r.tickets);N=sum(t);p=tuple(F(x,N)for x in t)
                    keep=get(r.parent,"keep")if p[0]else None;expand=None
                    if p[1]:
                        A=_row(alt(i),L)
                        if len(A)!=len(r.alternatives):raise ValueError("actual complete lens alternative row")
                        Q=[]
                        for a,w in zip(r.alternatives,A):
                            if not w:Q.append(None);continue
                            S=[]
                            for s,j in zip(a.template.signatures,a.calls):
                                if j>=i:raise ValueError("actual strictly lower lens call")
                                S.append(get(s,"child")if j<0 else self.lenses[j])
                            Q.append(_seq(L,S))
                        q=_mix(L,A,Q);expand=Node(q.denominator,q.max_gates,q.max_alternatives+1,q.max_leaves,q.max_fresh_leaves,q.max_depth)
                    q=_mix(L,p,(keep,expand));q=Node(q.denominator,q.max_gates+1,q.max_alternatives,q.max_leaves,q.max_fresh_leaves,q.max_depth+1)
                    self.A.add(6+_limbs(q.denominator));self.lenses.append(q)
                R={(t,j):k for t,j,k in H.roots};C.add(3*len(R))
                for i,S in enumerate(schemas):
                    q=_seq(L,(self.lenses[R[i,j]]if (i,j)in R else get(s,"root")for j,s in enumerate(S)));self.A.add(6+_limbs(q.denominator));self.roots.append(q)
                if root_prob is not None:self.root=_mix(L,_row(root_prob,L),self.roots);self.A.add(6+_limbs(self.root.denominator))
            finally:C.close()
            self.valid=True
        except BaseException:self.close();raise
    def check(self):
        if not self.valid:raise ValueError("actual live hierarchy precision geometry")
    def close(self):self.valid=False;self.lenses.clear();self.roots.clear();self.root=None;self.A.close()
    def __enter__(self):self.check();return self
    def __exit__(self,*_):self.close()
    def quote(self,n,*,template=None,old_bytes=(),hazard=F(1,2),outer_denominator=1,whole_field=False,max_blocks=None,min_delimiter=None,owner_certified=False):
        """Fixed observed n RAW bytes. Default ONE root block only.
        Whole field requires actual bound on repeated root blocks,
        e.g. every interblock delimiter consumes >=min_delimiter raw
        bytes => B<=n//min_delimiter+1. Outer denominator is common
        factor per block (actual all outer choices). Same fixed prefield
        root/role rows or owner common multiple required. Byte-only
        PPM gauge, fresh END <= B*max fresh leaves.
        """
        self.check();L=self.L
        if owner_certified is not True or type(n)is not int or n<0 or type(outer_denominator)is not int or outer_denominator<1 or type(hazard)is not int and not isinstance(hazard,F)or not 0<hazard<=1 or type(whole_field)is not bool:raise ValueError("actual field structural/byte factor scope")
        B=1
        if whole_field:
            if template is not None:raise ValueError("whole field quote requires actual proper root template mixture (one-hot allowed)")
            if max_blocks is not None and(type(max_blocks)is not int or max_blocks<1)or min_delimiter is not None and(type(min_delimiter)is not int or min_delimiter<1):raise ValueError("actual positive repeated-block bound")
            Q=[]
            if max_blocks is not None:Q.append(max_blocks)
            if min_delimiter is not None:Q.append(n//min_delimiter+1)
            if not Q:raise ValueError("whole field requires actual finite root invocation bound")
            B=min(Q)
        elif max_blocks is not None or min_delimiter is not None:raise ValueError("block-only quote has no repeated-block claim")
        if template is None:q=self.root
        else:
            if type(template)is not int or not 0<=template<len(self.roots):raise ValueError("actual root template ID")
            q=self.roots[template]
        if q is None:raise ValueError("actual proper root template row required or quote per template")
        h=F(hazard);raw=tuple(old_bytes);exact=len(raw)==n;old_log=old_gain=0
        if exact:
            for p in raw:
                if type(p)is int:p=F(p)
                if not isinstance(p,F)or not 0<p<=1:exact=False;break
                old_log+=_ceil_log2(p.numerator);k=max(0,p.denominator.bit_length()-p.numerator.bit_length());old_gain+=k+int((p.numerator<<k)<p.denominator)
                L.charge()
        dlog=B*(_ceil_log2(q.denominator)+_ceil_log2(outer_denominator))+(n+B*q.max_fresh_leaves)*_ceil_log2(h.denominator)
        return dict(whole_field=whole_field,max_root_blocks=B,per_root_structural_denominator_bits=q.denominator.bit_length(),structural_denominator_bits_upper=1+B*_ceil_log2(q.denominator),max_gates=B*q.max_gates,max_alternative_calls=B*q.max_alternatives,max_leaves=B*q.max_leaves,max_fresh_leaves=B*q.max_fresh_leaves,max_depth=q.max_depth,
                    fixed_target_structural_fresh_den_bits_upper=1+dlog,
                    exact_relative_old_byte_factor=exact,
                    relative_common_den_bits_upper=1+dlog+old_log if exact else None,
                    relative_numerator_bits_upper=1+dlog+old_log+old_gain if exact else None,
                    named=self.A.n,scope="fixed raw target, explicit root block extent; structural denom + geometric BYTE fresh and actual old inverse; no arbitrary temporary or measured low-bit claim")

