"""Joint Bayesian input/semantic learner preserving actual local shadow law.

Outer finite bank of actual physical input-generator descriptors φ.
Conditional on φ, gate rows and semantic operation rows are independent
ONLY under declared fixed causal expert/semantic observers, updated on
the actual observed raw history independent of gate outcome. Exact
outer weights use actual joint evidence. Unknown grammar φ is not
treated as a conjugate Dirichlet variable through G(prefix) division.

Source RLI1 target-only adapter, no raw parser/old PPM traversal.
Actual deployed full-law provider/snapshots remain owner responsibility.
All priors explicit rational or actual length-framed code prior.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from decimal import Decimal
from struct import unpack_from
from hashlib import sha256
from bayesian_marked_forest import Arena,Bank,ONE,ZERO,pair,q,guard,u,rational,Read,vbytes,Refused
from latent_fact_forest import pair_cells

def dyadic(m,e,L):
    if type(m)is not int or m<=0 or type(e)is not int:raise ValueError("actual positive R32 endpoint")
    if e<0:
        k=min(-e,(m&-m).bit_length()-1);m>>=k;e+=k
    if L.bits is not None and max(m.bit_length()+max(e,0),1+max(-e,0))>L.bits:raise Refused("actual RLI1 endpoint width")
    return F(m<<e)if e>=0 else F(m,1<<(-e))

class RLI:
    """Actual immutable complete owner G_next/B_next packet.
    Chronological field lengths are owner metadata bound to the source
    digest, not a reconstruction of raw bytes. Includes actual STOP.
    """
    def __init__(self,packet,receipt,*,ppcp,gcp,source_sha256,field_lengths,trusted):
        if trusted is not True:raise ValueError("actual trusted immutable owner source/framing receipt")
        self.packet=memoryview(packet)
        try:
            if not self.packet.readonly or not self.packet.c_contiguous or self.packet.itemsize!=1:raise ValueError("actual immutable contiguous RLI1")
            self.old=sha256(ppcp).hexdigest();self.grammar=sha256(gcp).hexdigest();self.source=source_sha256
            A=tuple(tuple(x)for x in field_lengths)
            if any(len(x)!=2 or any(type(n)is not int or n<0 for n in x)for x in A):raise ValueError("actual source/query framing lengths")
            self.lengths=A;self.frames=len(A);self.raw_bytes=sum(map(sum,A));O=[0]
            for a,b in A:O.append(O[-1]+a+b+2)
            self.offsets=tuple(O);N=O[-1];self.N=N
            B=receipt.get('binding',{})
            if receipt.get('complete')is not True or receipt.get('fields')!=2*self.frames or receipt.get('committed_fields')!=2*self.frames or receipt.get('events')!=N or receipt.get('expected_events')!=N or receipt.get('packet_bytes')!=12+32*N:raise ValueError("actual complete RLI1 commit receipt")
            if B.get('source_framed_sha256')!=source_sha256 or B.get('old_cp_sha256')!=self.old or B.get('frames')!=self.frames or B.get('raw_bytes')!=self.raw_bytes or receipt.get('grammar_cp_sha256')!=self.grammar:raise ValueError("actual same source/old/grammar/framing")
            if len(self.packet)!=12+32*N or bytes(self.packet[:4])!=b'RLI1'or unpack_from('<Q',self.packet,4)[0]!=N or sha256(self.packet).hexdigest()!=receipt.get('RLI1_sha256'):raise ValueError("actual immutable RLI1 extent/hash")
        except BaseException:self.packet.release();raise
    def close(self):self.packet.release()
    def frame(self,i,L):
        if type(i)is not int or not 0<=i<self.frames:raise ValueError("actual frame index")
        for j in range(self.offsets[i],self.offsets[i+1]):
            L.charge();a,b,c,d=unpack_from('<QqQq',self.packet,12+32*j)
            if a<1<<63 or c<1<<63 or b>d or b==d and a>c:raise ValueError("actual canonical positive R32")
            x,y=dyadic(a,b,L),dyadic(c,d,L)
            if not 0<x<=y:raise ValueError("actual positive RLI1 ratio")
            yield ONE,(x,y)

class NeutralInput:
    """Exact old-only control, same actual framed source/PPM reference.
    No extra input ledger. Semantic branch can still have its own
    fixed proper conditional answer law."""
    def __init__(self,reference):
        self.old=reference.old;self.source=reference.source;self.lengths=reference.lengths
        self.offsets=reference.offsets;self.frames=reference.frames;self.raw_bytes=reference.raw_bytes;self.N=reference.N
        self.grammar=None
    def frame(self,i,L):
        if not 0<=i<self.frames:raise ValueError("actual frame index")
        for j in range(self.offsets[i],self.offsets[i+1]):L.charge();yield ONE,ONE

def code_prior(codes,L):
    """Actual length-framed descriptors, prefix-free by construction.
    Finite normalized code prior, not a population frequency estimate.
    Full branch library/generator code still charged by outer owner.
    """
    C=tuple(codes)
    if not C or any(type(c)is not bytes for c in C)or len(set(C))!=len(C):raise ValueError("actual distinct offered physical code descriptors")
    n=tuple(8*(len(u(len(c)))+len(c))for c in C);a=min(n)
    if L.bits is not None and max(n)-a+1>L.bits:raise Refused("actual code-prior weight width")
    W=tuple(F(1,1<<(x-a))for x in n);z=sum(W,F(0));V=tuple(x/z for x in W);guard(L,*V)
    return V,n

def prior(w,n,L):
    p=tuple(q(x,L)for x in w)
    if len(p)!=n or min(p,default=0)<=0 or sum(p)!=1:raise ValueError("actual explicit positive normalized finite prior")
    guard(L,*p);return p

@dataclass
class MixTrial:
    owner:object
    epoch:int
    mass:tuple
    evidence:tuple
    cells:int
    live:bool=True

@dataclass(frozen=True)
class WeightEnvelope:
    owner:object
    epoch:int
    weights:tuple
    beta:F

class Mixture:
    """Common-gauge positive finite posterior. Actual directed endpoints
    enclose relative masses, not independent normalized probabilities.
    A exact rational or owner's directed Decimal arithmetic.
    """
    def __init__(self,A,w):
        self.A=A;self.L=A.L;self.epoch=0;p=prior(w,len(w),self.L)
        self.mass=tuple(A.number(x)for x in p);self.cells=self._cells(self.mass)+self._anchor_cells(p);self.L.take(self.cells);self.closed=False;self.exact_anchor=p
    @staticmethod
    def _cells(M):return sum(2+pair_cells(x)for x in M)
    @staticmethod
    def _anchor_cells(w):return sum(1+vbytes(x)for x in w)
    def close(self):
        if not self.closed:self.closed=True;self.L.release(self.cells);self.cells=0;self.mass=();self.exact_anchor=None
    def _pair(self,v):
        a,b=v
        if self.A.precision is not None and isinstance(a,Decimal)and isinstance(b,Decimal)and a.is_finite()and b.is_finite()and 0<=a<=b:return a,b
        a,b=pair(v,self.L);return self.A.bound(a,b)
    def advance(self,M,values):
        A=self.A;L=self.L;X=tuple(values)
        if len(X)!=len(M):raise ValueError("actual finite branch evidence extent")
        old=A.sum(M)
        if old[0]<=0:raise Refused("actual positive finite posterior mass unresolved")
        N=tuple(A.mul(w,self._pair(v))for w,v in zip(M,X));z=A.sum(N)
        if z[0]<=0:raise Refused("actual positive observed mixture mass unresolved")
        r=A.div(z,old)
        # Exact common gauge = 1/z.upper, not independent
        # renormalization by uncertain posterior mass. Directed divide
        # encloses that exact operation and preserves all correlations.
        h=(z[1],z[1]);N=tuple(A.div(w,h)for w in N)
        return N,r
    def stage(self,values):
        N,r=self.advance(self.mass,values);n=self._cells(N);self.L.take(n)
        return MixTrial(self,self.epoch,N,r,n)
    def check(self,T):
        if T.owner is not self or T.epoch!=self.epoch or not T.live or T.cells!=self._cells(T.mass)or self.closed:raise ValueError("stale actual mixture stage")
    def discard(self,T):
        if T.owner is not self or not T.live:raise ValueError("actual retained mixture trial")
        T.live=False;self.L.release(T.cells)
    def commit(self,T):
        self.check(T);self.L.release(self.cells)
        self.mass=T.mass;self.cells=T.cells;T.live=False;self.epoch+=1;self.exact_anchor=None
    def posterior(self):
        z=self.A.sum(self.mass);P=[]
        for x in self.mass:
            a,b=self.A.div(x,z);b=min(b,self.A.one[1])
            if a>b:raise ArithmeticError("actual finite posterior probability enclosure")
            P.append((a,b))
        return tuple(P)
    def exact(self):
        if self.exact_anchor is not None:return self.exact_anchor
        p=self.posterior()
        if any(a!=b for a,b in p):raise Refused("exact finite posterior or declared proper envelope required")
        return tuple(q(a,self.L)for a,b in p)
    def envelope(self,beta):
        """For exact or bounded old branch weights and actual
        per-component whole-future Q_i >= beta_i P_i.
        Reweight v_i proportional upper(w_i)/beta_i, not arbitrary
        truncation. Returns prospective proper finite mixture and beta.
        """
        b=tuple(q(x,self.L)for x in beta)
        if len(b)!=len(self.mass)or min(b)<=0 or max(b)>1:raise ValueError("actual component dominance certificates")
        p=tuple((x,x)for x in self.exact_anchor)if self.exact_anchor is not None else self.posterior()
        u=tuple(q(x[1],self.L)/a for x,a in zip(p,b));z=sum(u,F(0));v=tuple(x/z for x in u)
        guard(self.L,*v,z)
        return WeightEnvelope(self,self.epoch,v,min(F(1),1/z))
    def replace(self,E):
        if E.owner is not self or E.epoch!=self.epoch or E.beta<=0:raise ValueError("actual prospective mixture envelope")
        old=self.cells;M=tuple(self.A.number(x)for x in E.weights);n=self._cells(M)+self._anchor_cells(E.weights)
        if n>old:self.L.take(n-old)
        if n<old:self.L.release(old-n)
        self.mass=M;self.cells=n;self.epoch+=1;self.exact_anchor=E.weights

@dataclass(frozen=True)
class DirTrial:
    owner:object
    cut:int
    trial:object
    evidence:tuple

class DirichletGate:
    """Conditional φ: actual public shadow-expert gate. Priors are
    independent per physical row; all repeated uses tied. Exact symbolic
    polynomial path. Large count-mixture resource refusal explicit."""
    def __init__(self,alpha,L,binding,reference_token):
        if type(binding)is not bytes or len(binding)!=32 or type(reference_token)is not bytes or len(reference_token)!=32:raise ValueError("actual gate/public context and old reference identity")
        self.D=Arena(alpha,L);self.B=Bank(self.D);self.L=L;self.binding=binding;self.reference=reference_token
        self.D.parameter_token=binding;self.D.binding=('actual public gate',binding)
    def close(self):self.D.close()
    def stage(self,events):
        D=self.D;cut=D.snapshot();R={};held=0
        try:
            for r,V in events:
                if type(r)is not int or not 0<=r<len(D.alpha):raise ValueError("actual public physical gate row")
                V=tuple(pair(p,D.L)for p in V)
                if len(V)!=len(D.alpha[r]):raise ValueError("actual gate expert extent")
                A=D.active[r]
                if all(V[j][0]==V[j][1]==V[A[0]][0] for j in A):z=D.constant(V[A[0]])
                else:
                    z=D.zero
                    for j in A:z=D.add(z,D.mul(D.mark(('choice',r,j)),D.constant(V[j])))
                # Actual balanced product by binary carry, no raw
                # event list and no fixed arbitrary degree threshold.
                S=R.get(r)
                if S is None:D.L.take(2);held+=2;S=[];R[r]=S
                k=0
                while k<len(S)and S[k]is not None:z=D.mul(S[k],z);S[k]=None;k+=1
                if k==len(S):D.L.take(1);held+=1;S.append(z)
                else:S[k]=z
            root=D.product(z for S in R.values()for z in S if z is not None)
            T=self.B.stage_relative(root,self.reference)
            return DirTrial(self,cut,T,T.probability)
        except BaseException:D.rollback(cut);raise
        finally:D.L.release(held)
    def check(self,T):
        if T.owner is not self or T.trial.owner is not self.B or T.trial.epoch!=self.B.epoch or T.trial.revision!=self.D.revision or T.trial.reference!=self.reference:raise ValueError("actual current relative gate stage")
    def commit(self,T):self.check(T);self.B.commit(T.trial)
    def discard(self,T):self.check(T);self.D.rollback(T.cut)
    def mean(self,r):return self.B.row_means((r,))[0][1]

@dataclass(frozen=True)
class FinTrial:
    owner:object
    epoch:int
    trials:tuple
    evidence:tuple

class FiniteGate:
    """Conditional exact discrete low-bit row bank. Offered rows and
    their actual decoded code descriptors supplied explicitly; not an
    arbitrary grid or invented prior. Work per actual row candidate.
    """
    def __init__(self,A,rows,codes,binding,reference_token,priors=None):
        if type(binding)is not bytes or len(binding)!=32 or type(reference_token)is not bytes or len(reference_token)!=32:raise ValueError("actual gate/public context and old reference identity")
        self.A=A;self.L=A.L;self.binding=binding;self.reference=reference_token;self.epoch=0;self.bank=[]
        self.rows=tuple(tuple(tuple(q(x,self.L)for x in p)for p in R)for R in rows)
        C=tuple(tuple(x)for x in codes)
        if len(C)!=len(self.rows)or priors is not None and len(priors)!=len(C):raise ValueError("actual finite gate row code geometry")
        try:
            for r,P in enumerate(self.rows):
                if not P or len(P)!=len(C[r])or len(set(P))!=len(P)or any(not p or len(p)!=len(P[0])or min(p)<0 or sum(p)!=1 for p in P):raise ValueError("actual proper distinct offered gate rows")
                w=code_prior(C[r],self.L)[0]if priors is None else prior(priors[r],len(P),self.L)
                self.bank.append(Mixture(A,w))
        except BaseException:self.close();raise
    def close(self):
        for m in self.bank:m.close()
        self.bank=[]
    def stage(self,events):
        A=self.A;L=self.L;M={};R=A.one;held=0
        try:
            for r,V in events:
                if type(r)is not int or not 0<=r<len(self.rows):raise ValueError("actual public physical gate row")
                P=self.rows[r];V=tuple(pair(p,L)for p in V)
                if len(V)!=len(P[0]):raise ValueError("actual gate expert extent")
                X=tuple(A.bound(a,b)for a,b in V);old=M.get(r,self.bank[r].mass)
                Z=tuple(A.sum(A.mul(A.number(x),v)for x,v in zip(p,X)if x)for p in P)
                new,z=self.bank[r].advance(old,Z);n=self.bank[r]._cells(new);L.take(n);held+=n
                if r in M:k=self.bank[r]._cells(M[r]);L.release(k);held-=k
                M[r]=new;R=A.mul(R,z)
            T=tuple((r,MixTrial(self.bank[r],self.bank[r].epoch,v,A.one,self.bank[r]._cells(v)))for r,v in sorted(M.items()))
            z=FinTrial(self,self.epoch,T,R);held=0 # ownership transfers to actual stage
            return z
        finally:L.release(held)
    def check(self,T):
        if T.owner is not self or T.epoch!=self.epoch:raise ValueError("actual current finite gate trial")
        for r,t in T.trials:self.bank[r].check(t)
    def commit(self,T):
        self.check(T)
        for r,t in T.trials:self.bank[r].commit(t)
        self.epoch+=1
    def discard(self,T):
        self.check(T)
        for r,t in T.trials:self.bank[r].discard(t)
    def mean(self,r):
        A=self.A;P=self.rows[r];w=self.bank[r].posterior()
        return tuple(A.sum(A.mul(v,A.number(p[j]))for v,p in zip(w,P))for j in range(len(P[0])))

@dataclass(frozen=True)
class Branch:
    """Actual complete portable descriptor for this input-generator
    choice and conditional gate/semantic prior policy. Caller binds
    actual grammar/input observer and semantic parameter identity.
    """
    code:bytes
    input:object
    gate:object
    semantic:object # bayesian_marked_forest.Bank
    semantic_token:bytes
    grammar_sha256:object # actual frozen shadow provider binding, or None for old-only

class Joint:
    """Conditional on each physical φ, exact separate gate/semantic
    belief. They are NOT marginally independent after φ uncertainty.
    A source frame input commit precedes its answer prediction/update.
    Batch input evidence telescopes the actual causal local law.
    """
    def __init__(self,A,branches,*,weights=None,trusted=False):
        if trusted is not True:raise ValueError("actual decoded branch descriptor/provider/public gate/semantic shadow binding must be certified by its owner")
        self.A=A;self.L=A.L;self.branches=tuple(branches);self.closed=False;self.failed=False
        if not self.branches:raise ValueError("actual finite outer input-CP bank")
        P=self.branches[0].input;self.source=P.source;self.old=P.old;self.lengths=P.lengths;self.frames=P.frames;self.frame_index=0;self.pending=False;self.frame_token=None
        self.reference=bytes.fromhex(self.old)
        C=tuple(b.code for b in self.branches)
        for b in self.branches:
            x=b.input
            if x.source!=P.source or x.old!=P.old or x.lengths!=P.lengths or x.offsets!=P.offsets or b.gate.L is not self.L or b.gate.reference!=self.reference or b.semantic.D.L is not self.L or type(b.semantic_token)is not bytes or len(b.semantic_token)!=32 or b.grammar_sha256!=x.grammar:raise ValueError("actual common old/source/framing and conditional branch ABI")
        if any(type(b.gate)not in(DirichletGate,FiniteGate)for b in self.branches):raise ValueError("actual installed gate posterior ABI")
        # EXACT input groups only: same actual provider object and gate
        # state/prior. Conditional semantic graphs can differ without
        # changing the gate posterior within this fixed input group.
        by={};groups=[]
        for i,b in enumerate(self.branches):
            j=by.get(id(b.gate))
            if j is None:by[id(b.gate)]=len(groups);groups.append([i])
            else:
                if b.input is not self.branches[groups[j][0]].input:raise ValueError("shared gate requires identical actual input provider")
                groups[j].append(i)
        self.input_groups=tuple(tuple(I)for I in groups)
        G=[id(self.branches[I[0]].gate.D)for I in self.input_groups if type(self.branches[I[0]].gate)is DirichletGate];S=[id(b.semantic.D)for b in self.branches]
        if len({id(b.semantic)for b in self.branches})!=len(C)or len(set(G+S))!=len(G)+len(S):raise ValueError("actual distinct semantic parameter states; sharing needs proof")
        if not C or any(type(c)is not bytes for c in C)or len(set(C))!=len(C):raise ValueError("actual distinct physical outer codes")
        self.code_lengths=tuple(8*(len(u(len(c)))+len(c))for c in C)
        w=code_prior(C,self.L)[0]if weights is None else prior(weights,len(C),self.L)
        self.code_prior_mode=weights is None
        self.outer=Mixture(A,w)
    def close(self):
        # Branch packet/observer/conditional banks remain owner lifetimes.
        if not self.closed:self.outer.close();self.closed=True
    def _check(self):
        if self.closed or self.failed:raise ValueError("actual joint state failed/closed")
    def input_frame(self,i,schedules,frame_token):
        """schedules per branch = actual causal physical public row IDs
        for every byte AND STOP of this frame. Caller certifies no
        gate/semantic latent branch dependent route; no target leakage.
        """
        self._check()
        if self.pending or i!=self.frame_index or type(i)is not int or not 0<=i<self.frames or frame_token is None:raise ValueError("actual input/answer source chronology")
        S=tuple(schedules)
        if len(S)!=len(self.branches):raise ValueError("actual branch schedule extent")
        T=[];V=None;E=[None]*len(self.branches)
        try:
            for I in self.input_groups:
                k=I[0];b=self.branches[k];R=S[k]
                # A shared gate is an exact same conditional posterior,
                # not a parameter tie guessed from equal current means.
                for j in I[1:]:
                    if S[j] is not R and not(type(S[j])is tuple and type(R)is tuple and S[j]==R):raise ValueError("actual same public route schedule required by shared input group")
                # zip(strict=True) detects any missing/extra STOP route.
                z=b.gate.stage(zip(R,b.input.frame(i,self.L),strict=True));T.append((b.gate,z))
                for j in I:E[j]=z.evidence
            # A common exact input factor cancels from the outer
            # posterior; do not widen it by multiplying/dividing the
            # same directed likelihood interval.
            if len(self.input_groups)>1:
                V=self.outer.stage(tuple(E));self.outer.check(V)
            for G,t in T:G.check(t)
        except BaseException:
            if V is not None and V.live:self.outer.discard(V)
            for G,t in T:G.discard(t)
            raise
        try:
            for G,t in T:G.commit(t)
            if V is not None:self.outer.commit(V)
            self.pending=True;self.frame_token=frame_token
            return E[0]if V is None else V.evidence
        except BaseException:self.failed=True;raise # fail-stop after mutation
    def answer(self,i,factors,frame_token):
        """Actual observed answer positive polynomial numerator and
        invariant mass per conditional φ, already built from matching
        input-only marked response. Original physical semantic rows.
        """
        self._check()
        if not self.pending or i!=self.frame_index or frame_token is not self.frame_token:raise ValueError("actual post-input answer chronology")
        X=tuple(factors)
        if len(X)!=len(self.branches):raise ValueError("actual conditional semantic factor extent")
        T=[];cuts=[];V=None
        try:
            for b,(f,token,r,z)in zip(self.branches,X):
                if f is not frame_token or token!=b.semantic_token or b.semantic.D.parameter_token!=token:raise ValueError("actual same observed frame and conditional semantic operation-bank binding")
                cuts.append((b.semantic.D,b.semantic.D.snapshot()))
                T.append(b.semantic.stage(r,z))
            V=self.outer.stage(tuple(t.probability for t in T));self.outer.check(V)
        except BaseException:
            if V is not None and V.live:self.outer.discard(V)
            for D,n in cuts:D.rollback(n)
            raise
        try:
            for b,t in zip(self.branches,T):b.semantic.commit(t)
            self.outer.commit(V);self.pending=False;self.frame_token=None;self.frame_index+=1
            return V.evidence
        except BaseException:self.failed=True;raise
    def outer_weights(self):self._check();return self.outer.posterior()
    def exact_law(self,branch_rows):
        """Actual complete causal predictive rows from each current
        branch (input after actual gate means or semantic answer).
        Exact point mixture only; intervals do not masquerade as law."""
        self._check();w=self.outer.exact();P=tuple(tuple(q(x,self.L)for x in p)for p in branch_rows)
        if len(P)!=len(w)or not P or any(len(p)!=len(P[0])or min(p)<0 or sum(p)!=1 for p in P):raise ValueError("actual complete proper branch laws")
        v=tuple(sum((a*p[j]for a,p in zip(w,P)),F(0))for j in range(len(P[0])));guard(self.L,*v);return v
    def weight_wire(self,binding):
        """Actual exact outer weight payload only; all component
        observer/gate/semantic trained snapshots priced separately.
        No directed interval midpoint checkpoint."""
        self._check()
        if type(binding)is not bytes or len(binding)!=32:raise ValueError("actual full joint CP binding")
        if self.pending:raise ValueError("actual committed joint frame boundary")
        w=self.outer.exact()
        return b'MJW1'+binding+u(self.frame_index)+u(len(w))+b''.join(sha256(b.code).digest()+rational(x)for b,x in zip(self.branches,w))


def blob(w):
    if type(w)is not bytes:raise ValueError("actual physical payload bytes")
    return u(len(w))+w
def joint_initial_wire(ppcp,codes,L,weights=None):
    """Actual wrapper byte tariff: shared old PPM once, actual complete
    owner branch descriptors, explicit prior policy. No free branch
    library. Owner branch decoder/semantics bound separately."""
    C=tuple(codes)
    if type(ppcp)is not bytes or not ppcp.startswith(b'JPP1')or not C or any(type(c)is not bytes for c in C)or len(set(C))!=len(C):raise ValueError("actual shared old CP and distinct complete branch descriptors")
    W=None if weights is None else prior(weights,len(C),L)
    return b'JBC1'+blob(ppcp)+u(len(C))+b''.join(blob(c)for c in C)+(b'\0'if W is None else b'\1'+b''.join(rational(x)for x in W))
def read_initial(w,L):
    R=Read(w,L)
    if R.get(4)!=b'JBC1':raise ValueError("actual joint physical wrapper")
    p=R.get(R.uint());C=tuple(R.get(R.uint())for _ in range(R.uint()));t=R.get(1)[0]
    if t>1:raise ValueError("actual outer prior policy tag")
    W=None if not t else tuple(R.ratio()for _ in C)
    if R.i!=len(w)or joint_initial_wire(p,C,L,W)!=w:raise ValueError("actual canonical joint wrapper")
    return p,C,W
def trained_wire(J,binding,shared_old_state,branch_states):
    """Actual full state framing of already verified committed owner
    branch snapshots: grammar observer, gate, semantic state, any
    branch-specific auxiliaries. Shared old PPM state exactly once.
    """
    S=tuple(branch_states)
    if len(S)!=len(J.branches)or any(type(s)is not bytes for s in S):raise ValueError("actual complete conditional branch snapshots")
    W=J.weight_wire(binding)
    return b'JBS1'+binding+blob(shared_old_state)+blob(W)+u(len(S))+b''.join(blob(s)for s in S)
def read_weight_wire(J,w,binding):
    """Restore exact outer weights only after owner restored the
    corresponding complete branch states and SAME source position.
    No assertion arbitrary valid state is historically reachable.
    """
    J._check();R=Read(w,J.L)
    if type(binding)is not bytes or len(binding)!=32 or R.get(4)!=b'MJW1'or R.get(32)!=binding:raise ValueError("actual full joint state binding")
    i,n=R.uint(),R.uint()
    if n!=len(J.branches)or not 0<=i<=J.frames or J.pending:raise ValueError("actual current source extent")
    W=[]
    for b in J.branches:
        if R.get(32)!=sha256(b.code).digest():raise ValueError("actual ordered physical branch identity")
        W.append(R.ratio())
    if R.i!=len(w):raise ValueError("trailing joint weights")
    p=tuple(W)
    if min(p)<0 or sum(p)!=1:raise ValueError("actual proper restored outer posterior")
    # Exact selected rational weights retained even if current
    # arithmetic executes their directed enclosures.
    z=b'MJW1'+binding+u(i)+u(len(p))+b''.join(sha256(b.code).digest()+rational(x)for b,x in zip(J.branches,p))
    if z!=w:raise ValueError("actual canonical outer state bytes")
    A=J.A;M=tuple(A.number(x)for x in p)
    n=J.outer._cells(M)+J.outer._anchor_cells(p);J.L.take(n);J.L.release(J.outer.cells)
    J.outer.mass=M;J.outer.cells=n;J.outer.exact_anchor=p;J.outer.epoch+=1;J.frame_index=i
def read_trained(w,binding,L):
    R=Read(w,L)
    if R.get(4)!=b'JBS1'or R.get(32)!=binding:raise ValueError("actual full trained wrapper binding")
    p=R.get(R.uint());W=R.get(R.uint());S=tuple(R.get(R.uint())for _ in range(R.uint()))
    if R.i!=len(w):raise ValueError("trailing complete joint state bytes")
    return p,W,S

