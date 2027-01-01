"""Complete positive frame-factor tape for LOCAL JBM1 evidence.

The local redraw factor of each actual source frame depends on global
shared simplex coordinates but NOT on previous posterior expansion.
Collect it once from actual soft block compiler. Whole chronological
joint evidence = prior integral of product of retained factors.
No global Bank stage/commit, no raw/provider replay, no chosen map.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from time import perf_counter
from bayesian_marked_forest import Refused,project,ebytes,pbytes,guard
from bayesian_map_head import State,joint
from latent_identity_registry import DIR
from jbm_local_blocks import prepare
from latent_rule_provenance import Arena
from predictive_state_operations import Refused as WorkRefused

@dataclass(frozen=True)
class Factor:
    terms:tuple # exact positive directed (sparse row exponent tuple, F pair)
    floor:F # actual certified strictly positive common old reserve

@dataclass(frozen=True)
class Frame:
    joint:Factor
    query:object # None if only complete joint evidence requested

class Tape:
    def __init__(self,L,source_token,old_token,reference,model_binding,expected,bits):
        if source_token is None or old_token is None or type(reference)is not bytes or len(reference)!=32 or type(expected)is not int or expected<1:
            raise ValueError('actual complete source/model factor tape identity')
        self.L=L;self.A=Arena(L);self.source_token=source_token;self.old_token=old_token;self.reference=reference;self.model_binding=model_binding
        self.expected=expected;self.bits=bits;self.frames=[];self.priors=();self.complete=False;self.closed=False;self.terms=0;self.prep_seconds=0.;self.refusal=None
    def close(self):
        if not self.closed:self.closed=True;self.frames=();self.priors=();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def bind(self,M,source_token,old_token,reference):
        if self.closed or M.binding()!=self.model_binding or source_token is not self.source_token or old_token is not self.old_token or reference!=self.reference:
            raise ValueError('actual same complete local factor law/source')
    def check(self,*,whole=True):
        if self.closed or whole and(not self.complete or len(self.frames)!=self.expected):raise ValueError('incomplete actual whole-source factor tape')
    def receipt(self):
        return dict(complete=self.complete,frames=len(self.frames),expected=self.expected,terms=self.terms,global_rows=len(self.priors),
            actual_prior_arities=tuple(len(a)for key,a in self.priors),factor_named=self.A.n,prepare_seconds=self.prep_seconds,
            limits=self.L.receipt(),refusal=self.refusal,scope='complete local frame factors only; no posterior integration')

def extract(D,r,floor,A):
    """One actual positive factor; project retains ALL its scopes,
    NEVER multiply by previous source history."""
    L=D.L
    if any(D.kind[k]!=DIR for k in D.scopes[r]):raise ValueError('local block factor retains hidden identity')
    P=project(D,r,D.scopes[r])
    try:
        Z=[]
        for e,p in sorted(P.terms.items()):
            L.charge(1+len(e));A.add(2+ebytes(e)+pbytes(p))
            if any(len(c)!=len(D.params[k])for k,c in e):raise ArithmeticError('actual complete prior exponent carrier')
            Z.append((e,p))
        if not Z:raise ArithmeticError('actual positive old reserve factor missing')
        return Factor(tuple(Z),floor)
    finally:P.close()

def collect(P,M,targets,By,L,reference_token,*,source_token,old_token,scope_for,owner_certified=False,keep_query=False):
    if not owner_certified or not M.local or not P.sealed or source_token is not P.source_token or old_token is not P.old_token or P.P.base!=M.P.base or P.P.features!=M.P.features or P.P.bank.wire()!=M.bank.wire()or P.P.G.wire()!=M.G.wire()or not callable(scope_for):
        raise ValueError('actual same complete chronological local donor/old law chart')
    Y=tuple(targets);A0=tuple(By);N=len(P.frames)
    if len(Y)!=N or len(A0)!=N or any(f.count!=1 for f in P.frames):raise ValueError('actual one frame per local redraw')
    T=Tape(L,source_token,old_token,reference_token,M.binding(),N,P.bits);S=None;t=perf_counter();H=Arena(L);seen=set()
    try:
        S=State(M,L,reference_token);D=S.D;reserve=1-M.rate;guard(L,reserve)
        # No posterior update: all local frame factors are causal
        # functions of public prior chart and the shared coordinates.
        for f,y,b in zip(P.frames,Y,A0):
            L.charge();scope=scope_for(f)
            if type(scope)is not bytes or scope in seen:raise ValueError('actual distinct local redraw scopes')
            H.add(1+len(scope));seen.add(scope)
            X=prepare(S,f,scope,owner_certified=True);cut=S.node_cut;A=Arena(L)
            try:
                q=extract(D,X.query,reserve,A)if keep_query else None
                j=extract(D,joint(X,y,b),reserve,A)
                A.add(2);T.frames.append(Frame(j,q));T.A.n+=A.n;A.n=0
                T.terms+=len(j.terms)+(0 if q is None else len(q.terms))
            finally:
                A.close()
                if D.snapshot()>cut:D.rollback(cut)
            if S.B.components or S.B.epoch!=0:raise ArithmeticError('actual factor collector must not commit global posterior')
        # New bucket rows are append-only. No identity is generated.
        R=tuple((k,tuple(D.params[i]))for i,k in enumerate(D.rows))
        if any(D.kind[i]!=DIR for i in range(len(R)))or any(not a or min(a)<=0 for k,a in R):raise ValueError('actual positive independent simplex priors')
        T.A.add(sum(4+len(k[1])+sum(pbytes((x,x))for x in a)for k,a in R)+len(T.frames))
        T.priors=R;T.frames=tuple(T.frames);T.complete=len(T.frames)==N
    except (Refused,WorkRefused,MemoryError)as e:
        T.refusal=str(e);T.complete=False
        # Partial tape intentionally not admitted to whole-source law.
    except BaseException:T.close();raise
    finally:
        if S is not None:S.close()
        H.close();T.prep_seconds=perf_counter()-t
    return T
