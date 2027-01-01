"""Actual portable matched public previous-group odds control BOP1.

Reuse exact old FNG LeafPolicy physical dictionary/IDs for active
source call scope, two positive primitive odds rows indexed by the
previous observed group (outside0, inside1), external warmup=2.
No latent state or extra old query. Active source profile is verified
on the same actual decoded code and known source/CP/mask/clock.
"""
from fractions import Fraction as F
from causal_native_package import u,blob,Reader as Code,finish
from broad_mass_learning import FULL
from broad_public_odds import rate_wire,rate_read,value
from broad_role_transport import Channel
from leaf_role_policy import LeafPolicy,base_bank
from role_operator_library import Binding
from role_old_law import old_definition

Z=(F(1),F(1))
def pair(q):
    q=tuple(map(F,q))
    if len(q)!=2 or min(q)<=0:raise ValueError('actual two positive public odds rows')
    return q
def pair_key(q):return b''.join(blob(rate_wire(r))for r in q)

def bank_wire(A):
    a=b'\0'+u(len(A))+b''.join(blob(rate_wire(r))for q in A for r in q)
    K=tuple(sorted({r for q in A for r in q},key=rate_wire));I={r:i for i,r in enumerate(K)}
    b=b'\1'+u(len(K))+b''.join(blob(rate_wire(r))for r in K)+u(len(A))+b''.join(u(I[r])for q in A for r in q)
    return min((a,b),key=lambda z:(len(z),z))

class PairLeafModel:
    def __init__(self,old,mask,default=Z,rows=(),warmup=2,base=None):
        if type(old)is not bytes or type(mask)is not int or not 0<mask<FULL or type(warmup)is not int or warmup<1:raise ValueError('actual matched previous-group control')
        B=base_bank(old)if base is None else base_bank(base)
        if base is not None and B.cp!=old_definition(old).base_cp:raise ValueError('actual old FNG base identity')
        d=pair(default);R=tuple((i,pair(q))for i,q in rows)
        def table(d,R):
            K=tuple(sorted({q for q in (d,*(q for i,q in R))if q!=Z},key=pair_key));I={q:i for i,q in enumerate(K)}
            def bind(q):return None if q==Z else Binding(I[q],())
            return K,LeafPolicy(B,bind(d),tuple((i,bind(q))for i,q in R))
        K,P=table(d,R)
        def dec(b):return Z if b is None else K[b.program]
        d=dec(P.default);R=tuple((i,dec(b))for i,b in P.leaf_rows);K,P=table(d,R)
        self.old=old;self.mask=mask;self.channel=Channel.fair(mask);self.base=B;self.warmup=warmup
        self.pairs=K;self.policy=P;self.default=d;self.rows=R
    def compiled_pairs(self):
        return tuple(Z if b is None else self.pairs[b.program]for b in self.policy.compiled_leaves())
    def bank_wire(self):return bank_wire(self.pairs)
    def wire(self):
        return b'BOP1'+blob(self.old)+blob(self.channel.wire())+u(self.warmup)+blob(self.bank_wire())+blob(self.policy.wire())
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'BOP1':raise ValueError('actual paired public odds CP')
        old=R.blob();A=Channel.read(R.blob());warm=R.uint()
        if not A.binary_set:raise ValueError('actual fair binary channel')
        K0=R.blob();J=Code(K0);t=J.raw(1)[0]
        if t==0:K=tuple((rate_read(J.blob()),rate_read(J.blob()))for _ in range(J.uint()))
        elif t==1:
            V=tuple(rate_read(J.blob())for _ in range(J.uint()))
            K=tuple((V[J.uint()],V[J.uint()])for _ in range(J.uint()))
        else:raise ValueError('actual paired odds code bank')
        finish(J,bank_wire(K));P=LeafPolicy.read(R.blob(),old)
        def get(b):
            if b is None:return Z
            if b.selectors or not 0<=b.program<len(K):raise ValueError('actual paired public binding')
            return K[b.program]
        M=cls(old,A.groups[0],get(P.default),tuple((i,get(b))for i,b in P.leaf_rows),warm)
        finish(R,M.wire());return M
    @property
    def paid_bytes(self):return len(self.wire())-len(self.old)
    def rate(self,h,depth,prev):
        if depth<self.warmup:return F(1)
        if prev is None:raise ValueError('actual previous observed group')
        b=self.policy.choose_leaf(self.base.leaf(h))
        return F(1)if b is None else self.pairs[b.program][(self.mask>>prev)&1]
    def reader(self):return PairReader(self)

class PairReader:
    def __init__(self,M):self.M=M;self.reset()
    def reset(self):self.depth=0;self.history=b'';self.prev=None
    def ratio(self,y,q):
        r=self.M.rate(self.history,self.depth,self.prev);q=F(q)
        if not 0<=q<=1:raise ValueError('actual old set mass')
        return (r if (self.M.mask>>y)&1 else 1)/(1+(r-1)*q)
    def law(self,B):
        B=tuple(map(F,B))
        if len(B)!=256 or min(B)<0 or sum(B)!=1:raise ValueError('actual old base row')
        q=sum(B[y]for y in range(256)if (self.M.mask>>y)&1);r=self.M.rate(self.history,self.depth,self.prev);d=1+(r-1)*q
        return tuple(b*(r if (self.M.mask>>y)&1 else 1)/d for y,b in enumerate(B))
    def observe(self,y):
        if type(y)is not int or not 0<=y<256:raise ValueError('actual observed byte')
        self.depth+=1;self.prev=y;n=self.M.base.D
        self.history=(self.history+bytes([y]))[-n:]if n else b''

def matched_pair(old,mask,latent_policy,rates,*,warmup=2,base=None):
    if not isinstance(latent_policy,LeafPolicy):raise ValueError('actual existing old leaf policy')
    B=base_bank(old)if base is None else base_bank(base)
    if B.cp!=latent_policy.leaf_base_cp:raise ValueError('actual identical old FNG base')
    q=pair(rates)
    M=PairLeafModel(old,mask,q if latent_policy.default is not None else Z,tuple((i,q if b is not None else Z)for i,b in latent_policy.leaf_rows),warmup,B)
    if q!=Z and any((x!=Z)!=(b is not None)for x,b in zip(M.compiled_pairs(),latent_policy.compiled_leaves())):raise ArithmeticError('actual complete causal activation equivalence')
    return M

def matched_pair_score(cp,profiles,latent_policy,bits,W,expected_calls,*,expected_old,expected_mask,warmup=2):
    """Independent decoded active packet score. Complete selected
    profile group IDs 0 outside, 1 inside prior *observed* group.
    Caller verifies exact source chronology and q packet identity.
    """
    M=PairLeafModel.read(cp);Q=M.compiled_pairs();A=set(q for q in Q if q!=Z)
    if len(A)>1 or M.base.cp!=latent_policy.leaf_base_cp or len(profiles)!=2 or M.old!=expected_old or M.mask!=expected_mask or M.warmup!=warmup:raise ValueError('actual matched CP, source/base/channel/clock')
    if A:
        q=next(iter(A))
        if any((x!=Z)!=(b is not None)for x,b in zip(Q,latent_policy.compiled_leaves())):raise ValueError('actual matched activation')
    else:q=Z
    if sum(p.N for p in profiles)!=expected_calls:raise ValueError('actual complete selected active count')
    T=[value(p,r,bits,W)for p,r in zip(profiles,q)];l=sum(x[0]for x in T);h=sum(x[1]for x in T);f=8*M.paid_bytes*(1<<bits)
    return dict(raw=(l,h),paid=(l-f,h-f),fee=f,calls=expected_calls,cp_bytes=len(cp))
