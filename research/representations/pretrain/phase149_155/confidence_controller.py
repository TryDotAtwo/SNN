"""QPC1 actual deterministic confidence-reset observer of BPM mode1.

Same public provider, actual old law, programs and effects. Every
emitted role's neutral observation posterior is a deterministic
confidence statistic, optionally mapped to a proper finite codebook.
Internal operations remain the actual normalized kernels. No emitted
likelihood feedback: exact identity is existing detached BPM1 with
same physical code; generic joint fallback for correlations. Separate
specialized direct finite-code store can execute same law.
"""
from fractions import Fraction as F
from causal_native_package import u,blob,Reader as Code,finish,index
from predictive_state_operations import Refused,ticks
from broad_categorical_roles import Variable,Posterior
from persistent_broad_roles import Model as BPM,Provider,compile_call,source_gates
from confidence_quantizer import Quantizer,box,linear_extreme,prob
from broad_coupled_bound import Root

class Model:
    def __init__(self,B,quantizers):
        if not isinstance(B,BPM):raise ValueError('actual BPM provider/program')
        B=B.with_mode(1)if B.mode!=1 else B;Q=tuple(quantizers)
        if len(Q)!=len(B.channels)or any(not isinstance(q,Quantizer)or q.K!=c.K for q,c in zip(Q,B.channels)):
            raise ValueError('actual one typed reset codec per emitted channel')
        self.B=B;self.quantizers=Q;self.old=B.old;self.base=B.base
    def wire(self):
        b=self.B.wire()
        if all(not q.tag for q in self.quantizers):return b
        Z=tuple(q.wire()for q in self.quantizers);K=tuple(sorted(set(Z)));I={w:i for i,w in enumerate(K)}
        a=b'\0'+b''.join(blob(w)for w in Z)
        c=b'\1'+u(len(K))+b''.join(blob(w)for w in K)+b''.join(u(I[w])for w in Z)
        return b'QPC1'+blob(b)+min((a,c),key=lambda z:(len(z),z))
    @classmethod
    def read(cls,w):
        if w.startswith(b'BPM1'):
            B=BPM.read(w)
            if B.mode!=1:raise ValueError('actual detached mode1 required')
            M=cls(B,tuple(Quantizer(c.K)for c in B.channels))
        else:
            R=Code(w)
            if R.raw(4)!=b'QPC1':raise ValueError('actual confidence checkpoint')
            B=BPM.read(R.blob());n=len(B.channels);t=R.raw(1)[0]
            if B.mode!=1:raise ValueError('actual neutral-reset baseline')
            if t==0:Q=tuple(Quantizer.read(R.blob())for _ in range(n))
            elif t==1:
                K=tuple(Quantizer.read(R.blob())for _ in range(R.uint()));Q=tuple(K[index(R.uint(),len(K))]for _ in range(n))
            else:raise ValueError('actual confidence code bank')
            M=cls(B,Q);finish(R,M.wire())
        if M.wire()!=w:raise ValueError('actual canonical confidence checkpoint')
        return M
    def reader(self,resources,limits,gate_cap,ref_cap):return Online(self,resources,limits,gate_cap,ref_cap)

def neutral_pmf(C,w,L):
    if len(w)!=C.K:raise ValueError('actual emitted unary carrier')
    P=tuple(L.mul(p,L.checked(x))for p,x in zip(C.prior,w))
    if min(P)<0 or sum(P)!=1:raise ValueError('actual normalized neutral observation posterior')
    return P
def neutral_box(C,I):
    I=tuple(tuple(z)for z in I)
    if len(I)!=C.K or any(not 0<=l<=h<=1/p for(l,h),p in zip(I,C.prior)):raise ValueError('actual directed neutral unary')
    return box(tuple((p*l,p*h)for(l,h),p in zip(I,C.prior)),C.K)

def reset_box(q,B):
    """Exact representative if observation/code cell is certified.
    General interval-envelope runtime is separate; no midpoint path."""
    B=box(B,q.K)
    if q.tag:return q.rep[q.certified(B)]
    if any(l!=h for l,h in B):raise Refused('actual exact neutral confidence unresolved')
    return prob(tuple(l for l,h in B))

def likelihood(Q,V,C,w,L):
    p=Q.predict(V);r=F(0)
    for a,b in zip(p,w):r=L.add(r,L.mul(a,b))
    if r<=0:raise ArithmeticError('actual positive emitted reserve')
    return r

class Online:
    def __init__(self,M,resources,L,gate_cap,ref_cap):
        self.M=M;self.B=M.B;self.L=L;self.gate_cap=gate_cap;self.ref_cap=ref_cap
        self.old=self.B.base.reader(resources)
        if not self.old.exact:self.old.close();raise Refused('actual exact confidence reader needs exact old law')
        self.P=Provider(self.B,L,ref_cap);self.reset()
    def reset(self):
        self.old.reset();self.P.reset();self.Q=Posterior(self.L);self.next_id=0;self.failed=False
    def check(self):
        if self.failed:raise RuntimeError('actual confidence observer failed, reset/replay')
    def law(self):
        self.check();B=tuple(a for a,b in self.old.weights());p=self.P.pending
        if p is None:return B
        Q=self.Q.clone();C=self.B.channels[self.B.roles[p.role].channel]
        for g in compile_call(self.B,p,self.next_id,self.L,self.gate_cap,self.ref_cap):
            if g.target:return C.decode_row(B,Q.predict(g.V),self.L)
            if Q.step(g.V,(F(1),)*g.V.dim)!=1:raise ArithmeticError('actual normalized pretarget gate')
            Q.drop(g.drop_after)
        raise ArithmeticError('actual complete confidence prediction')
    def greedy(self):
        B=self.law();return min(range(256),key=lambda y:(-B[y],y))
    def observe(self,y):
        self.check();index(y,256);p=self.P.pending;e=self.old.event(y);L=self.L
        try:
            if p is None:
                a,b=self.old.observe(y)
                if a!=b:raise ArithmeticError('actual exact old byte')
                self.P.after(y,e);return a
            Q=self.Q.clone();k=self.B.roles[p.role].channel;C=self.B.channels[k];Z=self.M.quantizers[k]
            B=tuple(a for a,b in self.old.weights());w=C.exact_unary(B,y,L)
            it=compile_call(self.B,p,self.next_id,L,self.gate_cap,self.ref_cap);r=None
            while True:
                try:g=next(it)
                except StopIteration as ex:R=ex.value;break
                if g.target:
                    r=likelihood(Q,g.V,C,w,L) # same detached law; no likelihood feedback
                    a=Z.reset(neutral_pmf(C,w,L))
                    if Q.step(Variable(g.V.id,C.K,None,prior=tuple(map(L.checked,a))),(F(1),)*C.K)!=1:
                        raise ArithmeticError('actual proper confidence reset')
                elif Q.step(g.V,(F(1),)*g.V.dim)!=1:
                    raise ArithmeticError('actual proper internal state')
                Q.drop(g.drop_after)
            if r is None:raise ArithmeticError('actual emitted gate')
            a,b=self.old.observe(y)
            if a!=b:raise ArithmeticError('actual exact old byte')
            Q.drop(self.P.commit(R,self.ref_cap,e));self.next_id=R.next_id;self.P.after(y,e);self.Q=Q
            z=L.mul(a,r)
            if not 0<z<=1:raise ArithmeticError('actual positive proper raw likelihood')
            return z
        except BaseException:self.failed=True;raise
    def close(self):self.old.close()

def source_partition(M,gates,unary,L):
    """Exact directed SOURCE ratio reference when all previous confidence
    cells are certified (identity needs exact observation). Actual
    operation posterior in neutral-reset controller exact even if
    CURRENT observed old-law unary is only enclosed: optimize linear
    response over actual neutral simplex box. Ambiguity explicitly
    refused; caller may use direct envelope or exact replay fallback.
    """
    doc=None;Q=None
    for g in gates:
        if g.doc!=doc:
            if doc is not None and g.doc<=doc:raise ValueError('actual source document chronology')
            doc=g.doc;Q=Posterior(L)
        if g.gate is None:Q.drop(g.drop);continue
        V=g.gate
        if g.role is None:
            if Q.step(V,(F(1),)*V.dim)!=1:raise ArithmeticError('actual proper internal source gate')
        else:
            k=M.B.roles[g.role].channel;C=M.B.channels[k];q=M.quantizers[k]
            B=neutral_box(C,unary(g,C));p=Q.predict(V);w=tuple(L.div(a,b)for a,b in zip(p,C.prior))
            a=linear_extreme(B,w,False);b=linear_extreme(B,w,True)
            if not 0<a<=b:raise ArithmeticError('actual strict emitted prior reserve')
            yield a,b
            r=reset_box(q,B)
            if Q.step(Variable(V.id,C.K,None,prior=r),(F(1),)*C.K)!=1:
                raise ArithmeticError('actual proper source confidence encode')
        Q.drop(g.drop)

def graph_uses(gates,W,records,*,deterministic_internal=None):
    """Per emitted neutral ROOT actual number of distinct downstream
    emitted likelihood factors that can depend on that root. Works for
    arbitrary internal gates and aliases via conservative ancestry.
    Expected loss bound needs only changed emitted root distributions;
    internal noise distribution unchanged. Same actual public topology
    across quantizers is essential. Source only, actual trace liveness.
    """
    doc=None;live={};uses={};p={};last=-1;n=0
    def check(r=0):
        if n+len(uses)+len(p)+r>records:raise Refused('actual neutral-root use frontier')
        W.charge(1+r,n+len(uses)+len(p)+r,'actual source confidence dependence')
    def finish_doc():
        for v,k in uses.items():
            if k:yield p[v],k
    for g in gates:
        if g.doc!=doc:
            if doc is not None:
                if g.doc<=doc:raise ValueError('actual chronological source reset')
                yield from finish_doc()
            doc=g.doc;live={};uses={};p={};last=-1;n=0
        if g.gate is not None:
            V=g.gate
            if V.id<=last:raise ValueError('actual fresh gate IDs')
            last=V.id;A=set()
            for a in V.args:
                for v in a.ids:
                    if v not in live:raise ValueError('actual live prior source root')
                    check(len(A)+len(live[v]));A.update(live[v])
            if g.role is not None:
                if V.op is not None:
                    # Target reset itself is independent of this
                    # emission. Only PRIOR roots affect its ratio.
                    for v in A:uses[v]+=1
                uses[V.id]=0;p[V.id]=g;A={V.id}
            elif deterministic_internal is not None:
                # Optional proven root pruning, e.g. constant gate;
                # arbitrary provider callback must preserve dependence.
                U=set(deterministic_internal(g,frozenset(A)))
                if not U<=A:raise ValueError('actual certified root subset')
                A=U
            D=frozenset(A);live[V.id]=D;n+=len(D)+1;check()
        for t in g.drop:
            if t not in live:raise ValueError('actual live source scope')
            n-=len(live[t])+1;del live[t]
    if doc is not None:yield from finish_doc()

def loss_bound(M,uses,unary,W,bits):
    """Actual directed log loss of same detached control after
    quantizing emitted reset roots, over actual full source graph.
    Each affected future emission expectation loses at most beta per
    distinct dependent root. Positive integration, no arbitrary
    prior/style or expected sample count. Source-only unless use
    counts/support bounds uniform all histories.
    """
    from confidence_quantizer import supremum,retention
    z=0;roots=0
    for g,d in uses:
        if type(d)is not int or d<0:raise ValueError('actual root use count')
        k=M.B.roles[g.role].channel;C=M.B.channels[k];q=M.quantizers[k]
        if not q.tag or not d:continue
        B=neutral_box(C,unary(g,C));U=supremum(B)
        beta=min(retention(U,q.rep[i])for i in q.possible(B))
        # Outer possible classes × whole box valid; tighter actual
        # cell-intersected extrema optional. No fictitious cell choice.
        if not beta:return None # no finite universal certificate
        z+=d*ticks(1/beta,bits)[1];roots+=1;W.charge(1,kind='actual all-use confidence loss bound')
    return dict(upper=z,bits=bits,affected_roots=roots,scope='same exact neutral-reset operations/provider; source dependency count')

