"""Optional exact pooled execution adapter for actual RCR1 Online.

The historical reference remains unchanged. Same actual owner PPM,
Bank.complete, Adaptive.update and start/reset. Only the grammar
continuation/atom contraction and target-only old query are replaced.
Predicted probabilities exact Fraction; native directed plan is a
separate resource/accuracy offer, not silently substituted.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from dataclasses import dataclass
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from hgm_primitive_trie import Pool,ZERO
from hgm_primitive_frontier import Field,OLD,RAW,LIT,ATOM,STOP,RAWSTOP
from recovered_online_role_reader import Online as Owner
from recovered_portable_role_checkpoint import restore

GLOBAL=(-1,);CONTEXT=(-4,)

@dataclass(frozen=True)
class Node:
    kind:int
    value:object
    dest:tuple

class Program:
    """Actual RCR template continuations; hash-cons suffixes, not
    source-specific pattern masks. Reference reps only for fallback.
    """
    def __init__(self,E,L):
        self.L=L;self.H=Arena(L);self.nodes=[];self.index={};self.rep={};self.rawrep={};self.root=None
        try:
            d=self.node(0,None,());R=[]
            for k,A in enumerate(E.ops):
                v=d;self.represent(v,("op",k,len(A)))
                for h in reversed(range(len(A))):
                    L.charge();a=A[h]
                    if a is None:
                        if v not in self.rawrep:self.H.add(3);self.rawrep[v]=(k,h)
                        v=self.node(2,CONTEXT if(k,h//2)==E.ro else GLOBAL,(v,))
                    elif a:v=self.node(1,a,(v,))
                    self.represent(v,("op",k,h))
                R.append(v)
            self.root=self.node(5,None,tuple(R));self.represent(self.root,("start",))
        except BaseException:self.close();raise
    def close(self):
        self.nodes.clear();self.index.clear();self.rep.clear();self.rawrep.clear();self.H.close()
    def node(self,k,v,D):
        if any(not 0<=i<len(self.nodes)for i in D):raise ValueError("actual acyclic static continuation")
        X=Node(k,v,D);i=self.index.get(X)
        if i is None:
            self.H.add(5+len(D)+(len(v)if type(v)in(bytes,tuple)else 0));i=len(self.nodes);self.nodes.append(X);self.index[X]=i
        return i
    def represent(self,i,s):
        if i not in self.rep:self.H.add(2+len(s));self.rep[i]=s

class ParseCapture:
    """Scoped, single-owner parser observation; no parse replacement.
    Actual Bank.complete calls old G.parse once, this borrows result.
    """
    def __init__(self,G):self.G=G;self.result=None
    def __getattr__(self,k):return getattr(self.G,k)
    def parse(self,body):
        if self.result is not None:raise ValueError("actual one Bank.complete canonical parse")
        self.result=self.G.parse(body);return self.result

class Rows:
    def __init__(self,E,L):
        self.E=E;self.L=L;self.H=Arena(L);self.P=None;self.ctx={};self.pending=Counter();self.pending_cells=0;self.pending_complete=True;self.stats=Counter()
        try:
            if tuple(E.M.G.tok.words)!=tuple(bytes((i,))for i in range(256))or E.M.G.tok.merges:
                raise Refused("actual causal byte identity RCR projection unavailable")
            self.P=Pool(L);self.global_root=self.P.add_many(ZERO,E.M.atoms)
            if self.P.mass(self.global_root)!=E.M.total-E.M.reserve:raise ArithmeticError("actual global atom ticket mass")
        except BaseException:self.close();raise
    def close(self):
        if self.P is not None:self.P.close();self.P=None
        self.H.close();self.ctx.clear();self.pending.clear()
    def end(self):
        E=self.E;t,d=E.M.rows[E.j];z=sum(d)
        D=E.M.G.source_delims if E.j==0 else E.M.G.query_delims
        return F(d[0],z),tuple((E.M.G.tok.words[k],F(n,z))for k,n in zip(D,d[1:]))
    def tickets(self,N):
        if N.kind!=5:raise ValueError("actual plain RCR template gate")
        T=self.E.M.rows[self.E.j][0];z=sum(T);return tuple(F(n,z)for n in T)
    def _context(self,ctx,N):
        k=self.ctx.get(ctx)
        if k is not None and k[0]==N:return k[1]
        E=self.E;R=E.B.C.get(ctx,{})
        h=self.P.add_many(ZERO,R.items())
        if self.P.mass(h)!=N:raise ArithmeticError("actual complete conditional donor row")
        if k is None:self.H.add(4+len(ctx))
        self.ctx[ctx]=N,h;self.stats["context_rebuilds"]+=1;return h
    def leaf(self,k):
        E=self.E;ctx=E.B.context()if k==CONTEXT else None
        if k not in(GLOBAL,CONTEXT):raise ValueError("actual plain RCR capture row")
        n=E.B.N.get(ctx,0)if ctx is not None else 0
        a=F(1,n+1);g=F(a,E.M.total);R=[(self.global_root,g)]if self.global_root!=ZERO else []
        if n:R.append((self._context(ctx,n),a))
        return a*F(E.M.reserve,E.M.total),tuple(R)
    def complete(self,body):
        """Actual owner public write, plus optional exact count journal.
        No second parse for primitive updates. Existing owner grammar
        canonical STOP writer still runs unchanged.
        """
        E=self.E;B=E.B;ctx=B.context();n=B.N.get(ctx,0)if ctx is not None else 0
        G=B.G;Q=ParseCapture(G);B.G=Q
        try:B.complete(body)
        finally:B.G=G
        if Q.result is None:raise ArithmeticError("actual canonical block parse receipt")
        i,V=Q.result
        if ctx is not None:
            m=B.N.get(ctx,0);wrote=i==E.ro[0]
            if m!=n+int(wrote):raise ArithmeticError("actual conditional ticket journal")
            k=self.ctx.get(ctx)
            if wrote and k is not None and k[0]==n:
                try:
                    h=self.P.add(k[1],V[E.ro[1]])
                    if self.P.mass(h)!=m:raise ArithmeticError("actual incremental donor ticket mass")
                    self.ctx[ctx]=m,h;self.stats["context_updates"]+=1
                except Refused:
                    # Old immutable classes still serve live cursors;
                    # stale row-root cache cannot serve later launches.
                    del self.ctx[ctx];self.H.drop(4+len(ctx))
        if self.pending_complete:
            try:
                for w in V:
                    self.L.charge()
                    if w not in self.pending:self.H.add(2+len(w));self.pending_cells+=2+len(w)
                    self.pending[w]+=1
            except Refused:
                self.pending.clear();self.H.drop(self.pending_cells);self.pending_cells=0;self.pending_complete=False
    def stop_update(self):
        """After actual owner M.update and old ready lease release."""
        E=self.E
        h=self.P.add_many(self.global_root,self.pending.items())if self.pending_complete else self.P.add_many(ZERO,E.M.atoms)
        if self.P.mass(h)!=E.M.total-E.M.reserve:raise ArithmeticError("actual complete old atom update")
        self.global_root=h;self.pending.clear();self.H.drop(self.pending_cells);self.pending_cells=0;self.pending_complete=True
        self.stats["global_updates"]+=1
    def compact(self):
        """Optional resource-selected field-boundary compaction.
        No live emitter can reference an old class after this call."""
        K=tuple(sorted(self.ctx));R=(self.global_root,*[self.ctx[k][1]for k in K])
        P,Q=self.P.copy_live(R,owner_certified=True);old=self.P
        try:
            C={k:(self.ctx[k][0],h)for k,h in zip(K,Q[1:])}
        except BaseException:P.close();raise
        self.P=P;self.global_root=Q[0];self.ctx=C;old.close()

class Online(Owner):
    """Drop-in optional exact quotient. Owns derived state only.
    Root's trusted RCP1 restore and unchanged old PPM state machinery.
    Caller retains actual physical AS/watchdog for all coexistent
    owner state, which this logical Arena does not represent.
    """
    def __init__(self,cp,P,g,C,ri,ro,L,*,owner_certified=False):
        if owner_certified is not True:raise ValueError("actual same RCR checkpoint/source owner")
        self.L=L;self.F=None;self.R=None;self.C0=None;self.fast_stats=Counter()
        super().__init__(cp,P,g,C,ri,ro)
        try:
            self.C0=Program(self,L);self.R=Rows(self,L);self._open()
        except Refused:self._shed(False)
        except BaseException:self._shed(False);self.valid=False;raise
    @classmethod
    def read(cls,z,L,*,owner_certified=False):
        return cls(*restore(z),L,owner_certified=owner_certified)
    def _open(self):
        self.F=Field(self.C0,self.R,self.R.P,self.L,self.lam,owner_certified=True)
    def _ref(self):
        """Expand current exact quotient ONLY for reference fallback
        or explicit prepare() API. No past PPM or raw history replay."""
        E=self.F;P=E.P;A=E.A;D=defaultdict(F);H=Arena(self.L)
        try:
            def add(k,q):
                self.L.charge()
                if not q:return
                if k not in D:H.add(4+len(k)+(len(k[1])if k[0]=="lit"else 0))
                D[k]=A.add(D[k],q)
            for k,q in E.V.D.items():
                self.L.charge();t=k[0]
                if t==OLD:add(("old",),q)
                elif t==STOP:add(("stop",),q)
                elif t==RAW:
                    i,j=self.C0.rawrep[k[1]];add(("femit",i,j),q)
                elif t==LIT:add(("lit",E.words[k[1]][k[2]:],self.C0.rep[k[3]]),q)
                elif t==ATOM:
                    d=self.C0.rep[k[1]]
                    for b,h,n in P.next(k[2]):
                        for w,c in P.words(h):add(("lit",bytes((b,))+w,d),A.mul(q,c))
            if sum(D.values())!=1:raise ArithmeticError("actual exact reference ready expansion")
            return dict(D)
        finally:H.close()
    def _shed(self,reference):
        if self.F is not None:
            if reference:self.W=self._ref()
            self.F.close();self.F=None
        if self.R is not None:self.R.close();self.R=None
        if self.C0 is not None:self.C0.close();self.C0=None
    def close(self):self._shed(False);self.valid=False
    def prepare(self):
        if not self.valid:raise ValueError("actual live online state")
        if self.F is None:return super().prepare()
        Q=self._ref();P=self.P.law();h=P[RAWSTOP]
        return Q,P,tuple(p/(1-h)for p in P[:RAWSTOP]),self.F.law(P)
    def law(self):
        if not self.valid:raise ValueError("actual live online state")
        if self.F is None:return super().law()
        try:return self.F.law(self.P.law())
        except Refused:
            self._shed(True);self.fast_stats["reference_fallbacks"]+=1;return super().law()
    def probability(self,y):
        if not self.valid or type(y)is not int or not 0<=y<=RAWSTOP:raise ValueError("actual raw target")
        if self.F is None:return super().law()[y]
        p=self.P.probability(y);h=self.P.M.h[self.P.phase]
        try:return self.F.probability(y,p,h)
        except Refused:
            self._shed(True);self.fast_stats["reference_fallbacks"]+=1;return super().law()[y]
    def _observe(self,y):
        if self.F is None:return super()._observe(y)
        p=self.P.probability(y);h=self.P.M.h[self.P.phase];S=None
        try:
            if y==RAWSTOP:z=self.F.probability(y,p,h)
            else:S=self.F.advance(y,p,h);z=S.z
        except Refused:
            self._shed(True);self.fast_stats["reference_fallbacks"]+=1;return super()._observe(y)
        # Below the actual owner mutates. Uncertain postcommit
        # failure is fail-stop by Owner.observe; never retry a byte.
        try:
            if self.P.observe(y)!=p:raise ArithmeticError("actual old observer target parity")
            if y==RAWSTOP:
                self.R.complete(bytes(self.partial));self.M.update(bytes(self.raw),self.j)
                self.F.close();self.F=None
                try:self.R.stop_update()
                except Refused:
                    # Entire observed old/public state already committed;
                    # discard only optional representation, no duplicate
                    # STOP or old update.
                    self._shed(False)
                Owner.start(self)
                if self.R is not None:
                    try:self._open()
                    except Refused:self._shed(False)
                self.fast_stats["stops"]+=1
            else:
                self.raw.append(y)
                if y in self.ds:self.R.complete(bytes(self.partial));self.partial.clear()
                else:self.partial.append(y)
                # Actual delimiter writes above are visible to new
                # launches, NOT to already retained atom/fresh states.
                S.finish();self.fast_stats["bytes"]+=1
            return z
        finally:
            if S is not None:S.close()
    def receipt(self):
        return dict(self.fast_stats,active=self.F is not None,
                    current=None if self.F is None else self.F.receipt(),
                    named=self.L.receipt(),scope="actual exact pooled RCR execution, no hardware throughput claim")

