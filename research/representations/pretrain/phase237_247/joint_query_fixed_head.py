"""Exact matched-input answer refinement of actual JQG2 query library.

The entire accepted query law is unchanged (including fixed primitive
recipe weights and n=0 fallback). After observing raw query, exact
positive posterior mass of each recipe branch drives a proper
old-relative conditional answer row. This posterior is a deterministic
public statistic; no claim of intrinsic latent superiority. No new
source observation, old predictor replay or hidden answer labels in
the query provider. Complete physical contextual CP and independent
decoded conditional source replay are required.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import Reader as Code,u,blob,finish,index
from raw_typed_answer import AnswerRow,compact_answer_wire,compact_answer_read
from latent_relation_head import NEUTRAL
from latent_relation_head_fit import Panel as HeadPanel,Fit as HeadFit
from latent_rule_provenance import Observation
from dynamic_clause_memory import Observer
from joint_latent_parse import Arithmetic,Refused
from phase234_query_library import decode as decode_query
from predictive_state_operations import ticks
from leaf_role_policy import ref_codec,read_refs


def query_prefix(R):
    """Find actual owner's JQG2 contextual component boundary, then call
    its real complete decoder (no replacement query semantics)."""
    p=R.i;R.blob();R.blob();n=R.uint()
    for _ in range(n):R.blob()
    for _ in range(n+1):R.uint()
    return b'JQG2'+R.z[p:R.i]


def weights(t,counts,Bx):
    """Complete directed posterior classes on actual raw query match.
    t positive primitive JQG2 weights (old + normalized recipe).
    n=0 branch is exactly OLD and grouped there. Each recipe emits a
    uniform distinct witness, query hit m=t*h/n. Only old numerator
    varies with the actual directed Bx; endpoints retain common
    denominator correlation, no midpoint or conditional-length oracle.
    """
    T=tuple(t);C=tuple(counts);a,b=map(F,Bx)
    if len(T)!=len(C)+1 or any(type(x)is not int or x<=0 for x in T)or not 0<a<=b<=1 or any(type(n)is not int or type(h)is not int or not 0<=h<=n for n,h in C):
        raise ValueError('actual normalized fixed query library inputs')
    v=T[0]+sum(q for q,(n,h)in zip(T[1:],C)if not n)
    M=tuple(F(q*h,n)if n else F(0)for q,(n,h)in zip(T[1:],C));s=sum(M,F(0))
    l=v*a;h=v*b;z=l+s;Z=h+s
    W=[((u(0),),(l/z,h/Z))]
    W.extend(((u(i),),(x/Z,x/z))for i,x in enumerate(M,1)if x)
    return tuple(W)


def row_prob(old,answer,answers,row):
    # Actual stopped old conditional answer mass, not AnswerRow's raw
    # base. Literal extra point is proper over the shared answer bank.
    from bisect import bisect_left
    j=bisect_left(answers,answer)
    q=dict(row.extra).get(j,0)if j<len(answers)and answers[j]==answer else 0
    return (row.reserve*F(old)+q)/row.total


class Model:
    """Actual contextual matched-input JQA1. Existing query CP stored
    exactly once (replace its tag, parse owner boundary). Head row
    IDs are actual positive recipe indices, old branch remains fixed.
    """
    def __init__(self,query_cp,answers,rows=()):
        self.query_cp=bytes(query_cp);self.old,self.bank,self.G,self.recipes,self.t=decode_query(self.query_cp)
        self.answers=tuple(answers);A=tuple(rows);D={}
        if tuple(sorted(set(self.answers)))!=self.answers or any(type(w)is not bytes for w in self.answers):
            raise ValueError('actual shared answer dictionary')
        for j,r in A:
            if type(j)is not int or not 1<=j<=len(self.recipes)or j in D or not isinstance(r,AnswerRow)or any(i>=len(self.answers)for i,v in r.extra):
                raise ValueError('actual unique recipe-conditioned answer row')
            if r!=NEUTRAL:D[j]=r
        self.rows=tuple(sorted(D.items()));self.D=D
    def head_wire(self):
        if not self.rows:return b''
        A=self.rows;K=len(self.answers);z=u(len(A))+b''.join(u(i)for i,r in A)
        p=b'\0'+b''.join(compact_answer_wire(r,K)for i,r in A)
        B=tuple(sorted(set(r for i,r in A),key=lambda r:compact_answer_wire(r,K)));I={r:i for i,r in enumerate(B)}
        q=b'\1'+u(len(B))+b''.join(compact_answer_wire(r,K)for r in B)+ref_codec(tuple(I[r]for i,r in A),len(B))
        return z+min((p,q),key=lambda x:(len(x),x))
    def wire(self):
        h=self.head_wire()
        return self.query_cp if not h else b'JQA1'+self.query_cp[4:]+h
    @classmethod
    def read(cls,w,answers):
        if w[:4]==b'JQG2':return cls(w,answers)
        R=Code(w)
        if R.raw(4)!=b'JQA1':raise ValueError('actual matched-input conditional answer model')
        q=query_prefix(R);n=R.uint();I=tuple(R.uint()for _ in range(n));K=len(answers);k=R.raw(1)[0]
        if k==0:A=tuple(compact_answer_read(R,K)for _ in I)
        elif k==1:
            B=tuple(compact_answer_read(R,K)for _ in range(R.uint()))
            A=tuple(B[index(j,len(B))]for j in read_refs(R,n,len(B)))
        else:raise ValueError('actual recipe head layout')
        M=cls(q,answers,tuple(zip(I,A)));finish(R,M.wire());return M
    def row(self,j):return self.D.get(j,NEUTRAL)
    def target(self,counts,Bx,By,y,L):
        """Proper conditional answer given observed raw query; same
        complete actual input law. Exact extrema in common Bx/By box:
        objective affine in By at fixed Bx, linear fractional in Bx at
        fixed By, hence all corners suffice (positive denominator).
        """
        C=tuple(counts);a,b=map(F,Bx);p,q=map(F,By)
        W=weights(self.t,C,(a,b))
        if not 0<p<=q<=1:raise ValueError('actual positive strongest old answer target')
        A=[]
        for x in (a,b):
            P=weights(self.t,C,(x,x))
            for z in (p,q):
                s=F(0)
                for k,(v,w)in P:
                    R=Code(k[0]);j=R.uint();finish(R,u(j));L.charge()
                    s+=v*row_prob(z,y,self.answers,self.row(j))
                A.append(s)
        L.charge(4);return min(A),max(A)
    def query_target(self,counts,Bx):
        a,b=map(F,Bx);T=self.t;C=tuple(counts)
        # same exact owner JQG2 marginal, no new head parameter.
        weights(T,C,(a,b)) # shape/positivity guard
        v=T[0]+sum(t for t,(n,h)in zip(T[1:],C)if not n)
        s=sum((F(t*h,n)for t,(n,h)in zip(T[1:],C)if n),F(0));d=sum(T)
        return (v*a+s)/d,(v*b+s)/d


@dataclass(frozen=True)
class Schema:
    # Internal head-fit ABI only. Keys are actual positive recipe IDs.
    queries:tuple=(Observer(0,1,()),)


def observation(t,counts,Bx,By,y,count=1):
    return Observation(weights(t,counts,Bx),y,tuple(map(F,By)),count)


class MatchedFit(HeadFit):
    """Existing exact directed proper head learner with old fallback
    frozen. It proposes actual recipe-row tickets and full contextual
    CP, no free hidden source head. Its all-rate upper may relax the
    frozen class (safe). Strict held-source replay is caller-bound.
    """
    ZERO=(u(0),)
    def price(self,rows):
        return super().price({k:r for k,r in rows.items()if k!=self.ZERO})
    def direction(self,W,V):
        return super().direction({k:r for k,r in W.items()if k!=self.ZERO},
                                 {k:r for k,r in V.items()if k!=self.ZERO})


def fit(query_cp,answers,observations,bits,W,records,source_token,old_token,verify,*,required=0,physical=None,field_bits=None,accept=None):
    """Actual same-input conditional source fit, baseline the entire
    accepted query-library CP (not original weaker JDL1). verify(w)
    Replay.raw is CONDITIONAL ANSWER ratio only, all actual frames;
    input exactly invariant by decoded CP construction.
    """
    M=Model(query_cp,answers);P=HeadPanel(observations,answers,bits,W,records);S=Schema()
    def build(p,H):
        D=[]
        for k,r in H.rows:
            if len(k)!=1:raise ValueError('actual recipe head key')
            R=Code(k[0]);j=R.uint();finish(R,u(j))
            if j:D.append((j,r))
        return Model(query_cp,answers,D).wire()
    # Nonempty head payload: count, >=one recipe index, layout,
    # proper compact row has >=min(4,1+K) bytes (owner proven).
    fee=8*(3+min(4,1+len(answers)))*(1<<bits)
    return MatchedFit(S,P,len(query_cp),required,source_token,old_token,build,verify,fee,
                      physical=physical,field_bits=field_bits,accept=accept).solve()

