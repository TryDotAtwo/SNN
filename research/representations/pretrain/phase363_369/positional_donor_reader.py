"""Portable exact LDP1 relative-age weighted LDJ reader.

Same actual STM underlying byte/STOP observer commits ONCE. Rooted and
detached LDJ donor occurrence counts are reweighted by the decoded
positive guard ticket d or d-num. Old mixture rates/renderer unchanged.
Generic age_histogram schedule/postings/direct exact fallback. Pair
reset state serialized as LPT1 wrapping actual LJT1 once; no private
raw link history survives the reset. Source-only, no data/run.
"""
from fractions import Fraction as F
from causal_native_package import Reader as Code,finish
from causal_completed_span import Provider,STOP
from local_donor_joint_reader import Model as LDJ
from shared_template_span_reader import Model as STM,Reader as STMReader
from stopped_span_lexical import Table
from phase333_shared_atom_span import valid_cut
from positional_donor_model import Model,Guard
from age_histogram import Classes,History,nb
from jmr_online import categorical,sym

def table_bytes(T):
    # Existing actual Table named node/word records + widened count
    # limbs when a root total exceeds one 64-bit count word.
    return T.named+(T.nodes+len(T.words))*max(0,nb(T.root.count)-8)

class Reader:
    def __init__(self,M,L,old=None,*,history_mode="auto",cache_bytes=None):
        if not isinstance(M,Model):raise ValueError("actual decoded LDP1")
        self.M=M;self.L=L;self.base=LDJ.read(M.old)
        self.old=old if old is not None else STMReader(STM.read(self.base.old),L)
        A=self.old.old.B.R.M;self.P=Provider(A.G,2);self.P.fields=self.old.P.fields
        if self.old.old.offset or self.P.fields%2 or self.old.M.wire()!=self.base.old or self.P.buf or self.old.P.buf or self.old.par:
            raise ValueError("actual complete local donor pair reset")
        self.outer=self.old.outer+len(M.wire())-len(self.base.old)
        self.valid=True;self.T=();self.p=();self.par=[];self._hist_base=0;self._building=0
        C=Classes.from_guard(M.guard);d=M.rate.denominator;n=M.rate.numerator
        self.tickets={c:d if c else d-n for c in C.ids}
        if min(self.tickets.values())<=0:raise ValueError("actual strict positive age score")
        self.history=History(C,self._history_check,L.integer,mode=history_mode,cache_bytes=cache_bytes)
        try:self.start()
        except BaseException:self.valid=False;raise
    def _history_check(self,n,prospective,kind):
        # L.resident last synchronized by prepare; during one actual
        # history transaction/table build, charge cumulative new bytes
        # relative to that snapshot, including coexistent scratch.
        self.L.check(n,self._building+max(0,prospective-self._hist_base),kind)
    def prepare(self):
        if not self.valid:raise ValueError("actual positional reader fail-stop")
        self._hist_base=self.history.named+self.history.scratch;self._building=0
        self.old.outer=self.outer+self._hist_base+sum(table_bytes(t)for t in self.T)+len(self.par)
        self.old.prepare()
    def _insert(self,T,w,n,Q):
        L=self.L;n=L.integer(n)
        if n<=0:raise ValueError("actual positive weighted rendered occurrence")
        root=L.integer(T.root.count+n);extra=max(0,nb(root)-8)
        # At most len(w) new trie nodes and one word record; new count
        # widths bounded by actual updated root total. Existing count
        # payload included in current _building.
        upper=T.named+17*len(w)+8+(T.nodes+len(w)+len(T.words)+1)*extra
        growth=max(0,upper-table_bytes(T));scratch=max(0,self.history.named+self.history.scratch-self._hist_base)
        L.check(1,self._building+scratch+growth,"actual weighted stopped donor insertion")
        T.add(w,n);self._building=sum(table_bytes(t)for t in Q)
    def start(self):
        self.T=();self.p=();self.par=[];self.prepare()
        A=self.old.old.B.R.M;p=A.next_field
        if self.P.phase!=p:raise ValueError("actual same old/provider field phase")
        T,K=A.rows[p];D=self.P.D[p];self.L.check(0,32,"actual empty weighted donor tables")
        Q=(Table(),Table());self._building=sum(table_bytes(t)for t in Q);L=self.L
        it=self.history.weights(self.tickets)
        try:
            for key,m,n in it:
                ns,V=key
                if not 0<=m<=n:raise ArithmeticError("actual rooted subset of detached")
                for i,t in enumerate(A.G.templates):
                    if tuple(t.namespaces)!=ns:continue
                    w=t.anchors[0]+b"".join(v+a for v,a in zip(V,t.anchors[1:]))
                    L.check(1+len(w),self._building+max(0,self.history.named+self.history.scratch-self._hist_base),"actual same prior donor renderer")
                    for d,z in enumerate(K):
                        if z and T[i] and valid_cut(D,w,d):
                            v=tuple(w)+(tuple(dict(D)[d])if d else(STOP,));ticket=L.integer(T[i]*z)
                            self._insert(Q[1],v,L.integer(n*ticket),Q)
                            if m:self._insert(Q[0],v,L.integer(m*ticket),Q)
        finally:it.close()
        self.T=Q;self.p=tuple(t.root for t in Q)
        self.c=tuple(L.div(a,t.root.count)if t.root.count else F(0)for a,t in zip(self.base.rates,Q))
        self.a=L.q(1-sum(a for a,t in zip(self.base.rates,Q)if t.root.count));self.prepare()
    def _ratio(self,p,y):
        z=tuple(t.children.get(y)if t is not None else None for t in self.p);L=self.L
        a=L.add(L.mul(self.a,p),sum(c*(t.count if t else 0)for c,t in zip(self.c,z)))
        b=L.add(self.a,sum(c*(t.count if t else 0)for c,t in zip(self.c,self.p)))
        return L.div(a,b)
    def probability(self,y):
        sym(y);self.prepare();q=self._ratio(self.old.probability(y),y);self.prepare();return q
    def p_byte(self,y):return self.probability(y)
    def law(self):
        self.prepare();Q=tuple(self._ratio(p,y)for y,p in enumerate(self.old.law()))
        if len(Q)!=257 or min(Q)<=0 or sum(Q)!=1:raise ArithmeticError("actual proper positive positional law")
        self.prepare();return Q
    def observe(self,y):
        sym(y);self.prepare()
        try:
            p=self.old.observe(y);q=self._ratio(p,y);self.a=self.L.mul(self.a,p)
            self.p=tuple(t.children.get(y)if t is not None else None for t in self.p);self.par.append(y);z=self.P.push(y)
            if all(t is None for t in self.p):self.a=F(1);self.c=(F(0),F(0))
            if z is not None:
                # Same actual owner complete span, no known target
                # segmentation before observation. All completed spans
                # advance age clock, including noarg and field STOP.
                ns=tuple(self.P.G.templates[z.template].namespaces);k=(ns,z.arguments)if ns else None
                self.prepare();self.history.commit(k,z.reset);self.start()
            else:self.prepare()
            return q
        except BaseException:self.valid=False;raise
    def greedy(self):
        Q=self.law();return max(range(257),key=lambda y:(Q[y],-y))
    def sample(self,entropy):
        return categorical(enumerate(self.law()),self.L,entropy)
    def generate(self,max_symbols,entropy):
        if type(max_symbols)is not int or max_symbols<0:raise ValueError("actual generation horizon")
        out=[]
        # Horizon checked BEFORE sampling. No discarded hidden draw.
        for _ in range(max_symbols):
            y=self.sample(entropy);self.observe(y)
            if y==STOP:return bytes(out),True
            out.append(y)
        return bytes(out),False
    def weighted_counts(self,*,force=None,tickets=None):
        """Private source parity API. No rendered target/gold lookup.
        One-hot class tickets optionally inspect exact class counts.
        Returned tuple is actual caller-owned diagnostic payload."""
        self.prepare();return tuple(self.history.weights(self.tickets if tickets is None else tickets,force=force))
    def snapshot(self):
        self.prepare()
        if self.par or self.P.buf or self.P.fields%2 or not self.history.reset_cut():
            raise ValueError("actual complete local donor pair reset snapshot")
        # At this cut LDJ stores ONLY its same old STM state + rates.
        # No duplicate STM tables/checkpoint or private link archive.
        o=self.base.trained(self.old.snapshot())
        return self.M.trained(o)
    @classmethod
    def restore(cls,w,L,*,history_mode="auto",cache_bytes=None):
        R=Code(w)
        if R.raw(4)!=b"LPT1":raise ValueError("actual LPT1")
        o=R.blob();g=Guard(R.raw(1)[0],R.uint());rate=F(R.uint(),R.uint())
        P=Code(o)
        if P.raw(4)!=b"LJT1":raise ValueError("actual same underlying LJT1")
        s=P.blob();rates=tuple(F(P.uint(),P.uint())for _ in range(2))
        old=STMReader.restore(s,L);base=LDJ(old.M.wire(),rates);finish(P,base.trained(s))
        M=Model(base.wire(),g,rate);finish(R,M.trained(o))
        return cls(M,L,old,history_mode=history_mode,cache_bytes=cache_bytes)
    def receipt(self):
        return {"valid":self.valid,"history":self.history.receipt(),"table_named":sum(table_bytes(t)for t in self.T),
                "rooted_total":0 if not self.T else self.T[0].root.count,"detached_total":0 if not self.T else self.T[1].root.count}

