"""HGM1: neutral nested typed role calls INSIDE actual Phase170 grammar.

The recovered old grammar is a proper WHOLE FIELD law, not the former
first-delimiter CBL law. Its latent template row, shared global atom
row/reserve, private capture END=1/2 and explicit outer delimiter/STOP
are all retained. Raw reserve emits actual BYTE-only old PPM content
row; all compatible paths share actual prefix. A decoded lens gate at a
capture invocation chooses old keep or a finite child template call.
Child leaves draw typed prior atoms plus the SAME raw geometric reserve,
shared child namespace atoms, or the matched old-global / fresh-only
controls. Optional prefix writer uses actual completed BYTE delimiter
blocks before each latent invocation, never the current unfinished block.
Transient prefix writes can be enabled even if that phase is excluded
from persistent write_mask. An old RCR1 root contextual keep row is
retained exactly at its actual physical output role; actual context
packet prelaunch count normalizes the old/global reserve and donors.
Actual complete
field canonical parser writes both old state and hierarchical child
state after observation. No target parse used in predictive dispatch.

Exact source ratio wrt old BYTE content product: deterministic emitted
chunks pay inverse old prefix mass, raw reserve bytes cancel locally.
Outer STOP/length correction is the owner Phase170 JPP1 conversion,
NOT a first-cut assumption. All ambiguous latent paths retained.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from decimal import Decimal as D,localcontext,ROUND_FLOOR,ROUND_CEILING
from collections import Counter,defaultdict
from causal_native_package import Reader,u,blob,finish
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from hierarchical_role_lens import Hierarchy,RootProvider,Forest
from point_role_writer import _sw,_sr

@dataclass(frozen=True)
class Model:
    old:bytes # complete actual JMR1 or RCR1 old checkpoint, stored ONCE
    hierarchy:Hierarchy
    mode:int=0 # typed child role, old global, fresh-only, child namespace
    read_mask:int=1 # actual field types receiving nested calls
    write_mask:int=3 # actual already completed fields writing child state
    prefix:bool=False # causal child writes at each complete actual raw byte delimiter
    def __post_init__(self):
        if type(self.old)is not bytes or not self.old or not isinstance(self.hierarchy,Hierarchy)or type(self.mode)is not int or self.mode not in(0,1,2,3)or type(self.prefix)is not bool or any(type(v)is not int or v not in range(4)for v in(self.read_mask,self.write_mask)):raise ValueError("actual source hierarchical grammar component")
    def wire(self):return b"HGM1"+blob(self.old)+blob(self.hierarchy.wire())+bytes((self.mode,self.read_mask,self.write_mask,self.prefix))
    @classmethod
    def read(cls,w,*,verify_old=None):
        R=Reader(w)
        if R.raw(4)!=b"HGM1":raise ValueError("actual portable hierarchical grammar")
        o=R.blob();h=Hierarchy.read(R.blob());m,r,v,p=R.raw(4)
        if p not in(0,1):raise ValueError("actual causal prefix child-writer flag")
        M=cls(o,h,m,r,v,bool(p));finish(R,M.wire())
        _,G,_=M.old_parts();M.hierarchy.bind(RootProvider(G))
        if verify_old is not None and verify_old(M.old) is not True:raise ValueError("actual old raw owner law")
        return M
    def base_parts(self):
        """Decode actual old grammar components, no duplicate parser.
        Actual JPP descriptor returned to its owner. RCR configuration
        retains physical root call scopes and context reset law."""
        from phase165_joint_raw_grammar import readblob,blob as oldblob
        from raw_lexical_odds import get
        from raw_typed_grammar import Grammar
        z=self.old;cfg=None
        if z[:4]==b"RCR1":
            from recovered_source_base import u as ru
            q,p=readblob(z,4);V=[]
            for _ in range(5):v,p=get(z,p);V.append(v)
            if p!=len(z)or V[0]not in(0,1)or b"RCR1"+oldblob(q)+b"".join(map(ru,V))!=z:raise ValueError("actual canonical causal role grammar descriptor")
            cfg=(V[0],tuple(V[1:3]),tuple(V[3:5]));z=q
        if z[:4]!=b"JMR1":raise ValueError("actual old Phase170 grammar checkpoint")
        pp,p=readblob(z,4);g,p=readblob(z,p);a,p=get(z,p);b,p=get(z,p)
        if p!=len(z)or not 0<a<b or g[:4]!=b"JAG1":raise ValueError("actual old proper grammar mixture")
        q,k=readblob(g,4)
        if k!=len(g):raise ValueError("actual old adaptive grammar descriptor")
        G=Grammar.read(q)
        if cfg is not None:
            if getattr(G.tok,"merges",None)or tuple(G.tok.words)!=tuple(bytes((i,))for i in range(256)):raise ValueError("actual old causal prefix grammar tokenizer")
            for t,j in cfg[1:]:
                if not 0<=t<len(G.templates)or not 0<=j<len(G.templates[t].namespaces):raise ValueError("actual old root role context scope")
        return pp,G,F(a,b),cfg
    def old_parts(self):return self.base_parts()[:3]

class ChildRows:
    """Actual deterministic observed latent-writer state. Root parent
    atom counts belong exclusively to original Adaptive; only genuine
    child mentions enter here. Gaps/model literals not copied as keys.
    """
    def __init__(self,H,L):
        self.program=H;self.L=L;self.H=Arena(L);self.valid=True;self.counts={};self.tries={};self.totals={};self.alts=[Counter()for _ in H.lenses];self.H.add(len(H.lenses));self.mentions=0;self.calls=0
    def close(self):self.valid=False;self.counts.clear();self.tries.clear();self.totals.clear();self.alts=[];self.H.close()
    def _add(self,s,w):
        L=self.L;L.charge(1+len(w))
        if s not in self.counts:self.H.add(4+len(s[1]));self.counts[s]=Counter();self.tries[s]={};self.totals[s]=1
        C=self.counts[s];T=self.tries[s];self.totals[s]+=1;self.mentions+=1
        if w not in C:self.H.add(2+len(w))
        C[w]+=1
        for y in w:
            if y not in T:self.H.add(2);T[y]={}
            T=T[y]
        if -1 not in T:self.H.add(1)
        T[-1]=C[w]
    def add(self,F0):
        if not self.valid or not F0.valid or F0.program!=self.program:raise ValueError("actual observed hierarchy forest")
        try:
            for m,s,w in F0.semantic():
                if m.parent>=0:self._add(s,w)
                if m.expanded:
                    self.L.charge();C=self.alts[m.lens]
                    if m.alternative not in C:self.H.add(2)
                    C[m.alternative]+=1;self.calls+=1
        except BaseException:self.valid=False;raise
    def alt_tickets(self,i):
        return tuple(self.alts[i][j]+1 for j in range(len(self.program.lenses[i].alternatives)))
    def row(self,s):return self.tries.get(s,{}),self.totals.get(s,1),1
    def state_wire(self):
        if not self.valid:raise ValueError("actual live child mutable state")
        # Actual additional mutable state, independently priced. Old
        # grammar/PPM state is NOT included; owner accounts it once.
        z=b"HGS1"+u(len(self.counts))
        for s,C in sorted(self.counts.items()):
            z+=_sw(s)+u(len(C))+b"".join(blob(w)+u(n)for w,n in sorted(C.items()))
        z+=u(len(self.alts))+b"".join(u(len(C))+b"".join(u(i)+u(n)for i,n in sorted(C.items()))for C in self.alts)
        return z
    @classmethod
    def read_state(cls,H,L,w):
        R=Reader(w)
        if R.raw(4)!=b"HGS1":raise ValueError("actual child mutable state")
        M=cls(H,L)
        try:
            S=set()
            for _ in range(R.uint()):
                s=_sr(R);H.check_sig(s)
                if s not in H.child_signatures or s in S:raise ValueError("actual child state signature")
                S.add(s)
                for _ in range(R.uint()):
                    b=R.blob();n=R.uint()
                    if not n or b in M.counts.get(s,{}):raise ValueError("actual canonical child count")
                    M._add(s,b)
                    # Increment the existing row directly; no repeated
                    # raw spelling insertions needed for count restore.
                    if n>1:
                        M.counts[s][b]=n;M.totals[s]+=n-1;M.mentions+=n-1;T=M.tries[s]
                        for x in b:T=T[x]
                        T[-1]=n
            if R.uint()!=len(H.lenses):raise ValueError("actual child alternative count bank")
            for i,C in enumerate(M.alts):
                for _ in range(R.uint()):
                    j,n=R.uint(),R.uint()
                    if j>=len(H.lenses[i].alternatives)or j in C or not n:raise ValueError("actual alternative count")
                    M.H.add(2);C[j]=n;M.calls+=n
            finish(R,M.state_wire());return M
        except BaseException:M.close();raise

@dataclass(frozen=True)
class Node:
    kind:int # 0 block return,1 literal,2 leaf row,3 lens gate,4 alt row,5 root template
    value:object
    dest:tuple # all child state IDs strictly smaller
# Leaf row key: (-1,) shared old global; (-2,) fresh-only; signature otherwise.
GLOBAL=(-1,);FRESH=(-2,);CONTEXT=(-4,)
def namespace(s):return (-3,s[0])

class Compiler:
    """Exact continuation hash-cons. No path enumeration. Reusable
    physical lens IDs stay tied across actual inlined call sites.
    Direct procedures below remain same-law fallback under code
    geometry refusal. Optional full topology keeps gate0 off-branches
    for proposed support birth, not for ordinary point evaluator.
    """
    def __init__(self,M,P,j,L,*,mode=None,full=False,context_sig=None):
        if j not in(0,1)or mode is not None and mode not in(0,1,2,3):raise ValueError("actual field/matched control")
        self.M=M;self.P=P;self.j=j;self.L=L;self.mode=M.mode if mode is None else mode;self.full=full;self.context_sig=context_sig;self.H=Arena(L);self.nodes=[];self.index={};self.root=None;self.memo={};self.valid=False
        H=M.hierarchy;G=P.G;calls={(t,p):k for t,p,k in H.roots}
        try:
            end=self.node(0,None,())
            R=[]
            for t,T in enumerate(G.templates):
                J=tuple(calls.get((t,p),-1)if M.read_mask>>j&1 else -1 for p in range(len(T.namespaces)))
                R.append(self.form(T.anchors,P.schemas[t],J,end,True))
            self.root=self.node(5,j,tuple(R));self.valid=True
        except RecursionError as e:self.close();raise Refused("actual finite hierarchy call compiler stack")from e
        except BaseException:self.close();raise
    def node(self,k,v,Dst):
        self.L.charge(1+len(Dst));N=Node(k,v,Dst)
        if N in self.index:return self.index[N]
        i=len(self.nodes)
        if any(not 0<=d<i for d in Dst):raise ArithmeticError("actual acyclic continuation state")
        self.H.add(5+len(Dst)+(len(v)if type(v)in(bytes,tuple)else 0));self.nodes.append(N);self.index[N]=i;return i
    def lit(self,w,d):return self.node(1,w,(d,))if w else d
    def leaf(self,s,d,root):
        k=(CONTEXT if s==self.context_sig else GLOBAL)if root else GLOBAL if self.mode==1 else FRESH if self.mode==2 else namespace(s)if self.mode==3 else s
        return self.node(2,k,(d,))
    def capture(self,s,k,d,root):
        keep=self.leaf(s,d,root)
        if k<0:return keep
        H=self.M.hierarchy;U=H.lenses[k];z=U.expand
        if not z and not self.full:return keep
        key=k,d,keep
        if key in self.memo:return self.memo[key]
        E=tuple(self.form(a.template.gaps,a.template.signatures,a.calls,d,False)for a in U.alternatives)
        x=self.node(4,k,E)
        q=self.node(3,k,(keep,x)) # physical gate, includes zero choices
        self.H.add(4);self.memo[key]=q;return q
    def form(self,A,S,J,d,root):
        d=self.lit(A[-1],d)
        for p in reversed(range(len(S))):
            d=self.capture(S[p],J[p],d,root);d=self.lit(A[p],d)
        return d
    def close(self):self.valid=False;self.nodes=[];self.index.clear();self.memo.clear();self.H.close()

class PrefixRows:
    """Transient causal child writes from actual public byte prefix.
    This mode admits the actual byte-identity tokenizer only, so each
    observed raw delimiter immediately completes its preceding block.
    No latent template/path boundary is used. Direct fallback may
    seek backwards by exact replay; ordinary flat pass is monotone.
    Prefix births are committed persistently only by the one full
    observed-field update, never twice across scoring bounds/controls.
    """
    def __init__(self,M,w,j):
        self.M=M;self.w=w;self.j=j;self.L=M.L;self.child=None;self.start=self.pos=0;self.revision=0
        if M.M.prefix and M.M.read_mask>>j&1:
            G=M.root.G
            if tuple(G.tok.words)!=tuple(bytes((i,))for i in range(256)):raise ValueError("actual prefix lens writer requires causal byte identity tokenizer")
            self.delims=frozenset(G.source_delims if j==0 else G.query_delims);self.child=ChildRows(M.M.hierarchy,self.L)
        else:self.delims=frozenset()
    def close(self):
        if self.child is not None:self.child.close();self.child=None
    def seek(self,p):
        if not 0<=p<=len(self.w):raise ValueError("actual completed raw prefix extent")
        if self.child is None:return None
        if p<self.pos:
            self.child.close();self.child=ChildRows(self.M.M.hierarchy,self.L);self.start=self.pos=0;self.revision+=1
        for i in range(self.pos,p):
            self.L.charge()
            if self.w[i] in self.delims:
                with Forest(self.M.root,self.M.M.hierarchy,self.w[self.start:i],self.L)as T:self.child.add(T)
                self.start=i+1;self.revision+=1
        self.pos=p;return self.child

class Adaptive:
    """Actual same Phase170 adaptive old grammar plus child lens state.
    Holds no raw field history; original base owns original atom trie.
    Named L charges the added child state/graph, existing old Adaptive
    and returned codec buffers are separate owner resources.
    All source learning controls share the same deterministic update.
    """
    def __init__(self,M,L,*,owner_certified=False):
        if not isinstance(M,Model)or owner_certified is not True:raise ValueError("actual same old grammar/byte law owner")
        from phase167_adaptive_raw_grammar import Adaptive as Old
        self.M=M;self.L=L;self.pp,G,self.rate,cfg=M.base_parts();self.root=RootProvider(G);M.hierarchy.bind(self.root)
        if M.prefix and tuple(G.tok.words)!=tuple(bytes((i,))for i in range(256)):raise ValueError("actual causal prefix lens writer requires byte identity tokenizer")
        self.base=Old(G);self.child=ChildRows(M.hierarchy,L);self.valid=True;self.compiled={};self.stats=Counter();self.rcr=None;self.context_sig=None;self.pending=None;self.PH=Arena(L);self.phase=0;self.frame_open=False
        try:
            if cfg is not None:
                from recovered_causal_role_grammar import Bank
                mode,ri,ro=cfg;self.rcr=Bank(G,ri,ro,mode);self.context_sig=self.root.schemas[ro[0]][ro[1]]
        except BaseException:self.close();raise
    def close(self):
        self.valid=False
        for C in self.compiled.values():C.close()
        self.compiled.clear();self.child.close();self.PH.close();self.pending=None;self.rcr=None
    def frame(self):
        """Actual old source/query frame context reset. Explicit call
        or automatic before first source ratio/update of each pair."""
        if not self.valid or self.pending is not None or self.phase!=0 or self.frame_open:raise ValueError("actual new input frame boundary")
        if self.rcr is not None:self.rcr.frame()
        self.frame_open=True
    def _field(self,w,j):
        if not self.valid or j not in(0,1)or type(w)is not bytes:raise ValueError("actual completed old grammar field")
        if self.rcr is None:return
        if not self.frame_open and j==0:self.frame()
        if not self.frame_open or self.phase!=j:raise ValueError("actual old RCR source/query clock")
        if self.pending is not None and self.pending[:2]!=(w,j):raise ValueError("actual same pending causal context packet")
    def prepare(self,w,j):
        """Source-only causal E packet. Existing actual RCR Bank
        advances ONCE through this observed field; each E[i] already
        freezes the prior raw prefix context at i. No later Bank state
        is inspected by score. Live reader instead advances after each
        observed byte, not via this eager source packet.
        """
        self._field(w,j)
        if self.rcr is None:return
        if self.pending is not None:return
        try:
            E=self.rcr.prepare(w,j)[1]
            self.PH.add(2+len(w)+sum(3+2*len(J)for N,J in E));self.pending=(w,j,tuple(E))
        except BaseException:self.valid=False;raise
    def context_row(self,i):
        if self.rcr is None or self.pending is None or not 0<=i<len(self.pending[2]):raise ValueError("actual frozen root launch context")
        return self.pending[2][i]
    def update(self,w,j):
        self._field(w,j)
        try:
            self.prepare(w,j)
            # Same actual canonical source parser, all persistent
            # child writes after complete field. Transient prefix
            # child writes independent of read controls are not here.
            if self.M.write_mask>>j&1:
                for b,k in self.root.G.blocks(w,bool(j)):
                    with Forest(self.root,self.M.hierarchy,b,self.L)as T:self.child.add(T)
            self.base.update(w,j);self.stats["fields"]+=1
            if self.rcr is not None:
                self.PH.close();self.pending=None;self.phase=1-j
                if j==1:self.frame_open=False
            elif self.frame_open and j==1:self.frame_open=False
        except BaseException:self.valid=False;raise
    def dynamic_row(self,k):return k==CONTEXT
    def leaf_key(self,s,root,mode):
        return (CONTEXT if s==self.context_sig else GLOBAL)if root else GLOBAL if mode==1 else FRESH if mode==2 else namespace(s)if mode==3 else s
    def row(self,k,delta=None,pos=None):
        # Shared child-namespace counts are sums of actual typed rows.
        # Keep separate trie roots, no duplicate persistent spelling
        # table. Repeated matching words across roots add in the DP.
        if k==GLOBAL:return (self.base.trie,),self.base.total,self.base.reserve
        if k==CONTEXT:
            N,_=self.context_row(pos);return (self.base.trie,),self.base.total*(N+1),self.base.reserve
        if k==FRESH:return (),1,1
        T=[];n=1
        for B in (self.child,delta):
            if B is None:continue
            S=tuple(s for s in B.counts if s[0]==k[1])if len(k)==2 and k[0]==-3 else (k,)
            self.L.charge(1+len(S))
            for s in S:
                if s in B.tries:T.append(B.tries[s]);n+=B.totals[s]-1
        return tuple(T),n,1
    def tickets(self,node,delta=None):
        if node.kind==3:return self.M.hierarchy.lenses[node.value].tickets
        if node.kind==4:
            i=node.value;A=self.child.alt_tickets(i)
            return A if delta is None else tuple(a+delta.alts[i][j]for j,a in enumerate(A))
        if node.kind==5:return self.base.rows[node.value][0]
        raise ValueError("actual physical latent choice state")
    def matches(self,k,w,i,delta=None):
        """Actual complete positive row matches, including empty
        atom. No target-compatible denominator renormalization."""
        T,n,r=self.row(k,delta,i);L=self.L
        for t in T:
            y=t.get(-1)
            if y is not None:yield i,y
            for j in range(i,len(w)):
                L.charge();t=t.get(w[j])
                if t is None:break
                y=t.get(-1)
                if y is not None:yield j+1,y
        if k==CONTEXT:
            _,J=self.context_row(i)
            for q,v in J:L.charge();yield q,v*self.base.total
    def _compiler(self,j,mode):
        k=j,mode
        if k not in self.compiled:
            # Only one active physical route at a time; cache cost
            # charged. A refused offer exposes same-law direct route.
            self.compiled[k]=Compiler(self.M,self.root,j,self.L,mode=mode,context_sig=self.context_sig)
        return self.compiled[k]
    def ratio(self,w,j,PL,PU,prec,lower,*,mode=None,route="auto"):
        """Directed ratio vs actual byte content mass, exact Phase170
        outer length factor still applied by caller. No source update."""
        if not self.valid or type(w)is not bytes or j not in(0,1)or len(PL)!=len(w)+1 or len(PU)!=len(w)+1 or route not in("auto","flat","direct")or type(lower)is not bool:raise ValueError("actual same source prefix inverse ledger")
        mode=self.M.mode if mode is None else mode
        if mode not in(0,1,2,3):raise ValueError("actual child row control")
        self.prepare(w,j)
        with localcontext()as c:
            c.prec=prec;c.rounding=ROUND_FLOOR if lower else ROUND_CEILING;c.Emin=-999999999;c.Emax=999999999
            def inv(i,k):return D(1)if i==k else PL[k]/PU[i]if lower else PU[k]/PL[i]
            if route!="direct":
                C=None
                try:
                    C=self._compiler(j,mode);v=_flat(self,C,w,j,inv);self.stats["flat"]+=1
                except Refused:
                    if route=="flat":raise
                    # Flat result never partly published. Shed optional
                    # compiled graph before exact procedure fallback.
                    if C is not None:self.compiled.pop((j,mode)).close()
                    self.stats["flat_refused"]+=1;v=_direct(self,w,j,inv,mode)
            else:v=_direct(self,w,j,inv,mode)
            if not v.is_finite()or v<0:raise ArithmeticError("actual nonnegative hierarchy ratio enclosure")
            return v
    def state_wire(self):
        if not self.valid or self.pending is not None:raise ValueError("actual completed hierarchical grammar field state")
        return self.child.state_wire()
    def receipt(self):
        if not self.valid:raise ValueError("actual live hierarchical grammar state")
        return dict(self.stats,child_mentions=self.child.mentions,matched_calls=self.child.calls,child_rows=len(self.child.counts),child_distinct=sum(len(C)for C in self.child.counts.values()),additional_state_bytes=len(self.state_wire()),compiled={str(k):len(C.nodes)for k,C in self.compiled.items()},named=self.L.receipt(),scope="same actual Phase170 whole-field law with paid hierarchical capture calls; no semantic quality claim")

def _flat(M,C,w,j,inv):
    """Compressed same-level fresh recurrence, exact positive
    topological per-position pass. Dense or sparse storage prechosen
    by actual named available cells (not a model restriction)."""
    L=M.L;n=len(w);K=len(C.nodes);H=Arena(L);Z=D(0);ONE=D(1);HALF=ONE/2
    dense=(n+1)*K<=max(0,L.cells-L.live)-K;h=None
    try:
        h=PrefixRows(M,w,j)
        H.add(K);R0=[Z]*K
        if dense:H.add((n+1)*K);R=[[Z]*(n+1)for _ in range(K)]
        else:H.add(K);R=[{}for _ in range(K)]
        def put(k,i,v):
            if not v:return
            if dense:R[k][i]+=v
            else:
                if i not in R[k]:H.add(2);R[k][i]=Z
                R[k][i]+=v
        def get(k,i):
            if dense:return R[k][i]
            if i not in R[k]:return Z
            v=R[k].pop(i);H.drop(2);return v
        d=M.base.rows[j][1];dw=tuple(M.root.G.tok.words[k]for k in(M.root.G.source_delims if j==0 else M.root.G.query_delims))
        D0=tuple(D(v)/D(sum(d))for v in d);put(C.root,0,ONE);out=Z
        # Actual prefix-conditioned local row coefficients freeze
        # at each capture/gate launch. The fresh continuation retains
        # its launch reserve via R0, not the newly changed row.
        P={};revision=-1;H.add(sum(4+len(N.dest)for N in C.nodes if N.kind>=2))
        for i in range(n+1):
            delta=h.seek(i)
            if revision!=h.revision:
                revision=h.revision
                for k,N in enumerate(C.nodes):
                    if N.kind==2:
                        T,t,r=M.row(N.value,delta,i);P[k]=(D(r)/D(t),D(t))
                    elif N.kind>=3:
                        t=M.tickets(N,delta);P[k]=tuple(D(v)/D(sum(t))for v in t)
            # Old RCR root keep row is separately prefix dynamic.
            for k,N in enumerate(C.nodes):
                if N.kind==2 and M.dynamic_row(N.value):
                    T,t,r=M.row(N.value,delta,i);P[k]=(D(r)/D(t),D(t))
            # Match cache at one actual raw position only. If named
            # memory refuses optional caching, repeat exact trie scan.
            X={};A=Arena(L);cache=True
            try:
                def matches(k):
                    nonlocal cache
                    if k in X:return X[k]
                    if not cache:return M.matches(k,w,i,delta)
                    V=Arena(L);Q=[]
                    try:
                        for t in M.matches(k,w,i,delta):V.add(2);Q.append(t)
                        A.add(V.n);V.close();X[k]=tuple(Q);return X[k]
                    except Refused:
                        V.close();A.close();X.clear();cache=False;return M.matches(k,w,i,delta)
                    finally:V.close()
                for k in reversed(range(K)):
                    L.charge();N=C.nodes[k];x=get(k,i)
                    if N.kind==0:
                        if i==n:out+=x*D0[0]
                        elif x:
                            for a,p in zip(dw,D0[1:]):
                                L.charge(1+len(a))
                                if w.startswith(a,i):q=i+len(a);put(C.root,q,x*p*inv(i,q))
                    elif N.kind==1:
                        a=N.value
                        if x:
                            L.charge(1+len(a))
                            if w.startswith(a,i):q=i+len(a);put(N.dest[0],q,x*inv(i,q))
                    elif N.kind==2:
                        rr,t=P[k];R0[k]=R0[k]*HALF+x*rr;put(N.dest[0],i,R0[k]*HALF)
                        if x:
                            for q,r in matches(N.value):L.charge();put(N.dest[0],q,x*(D(r)/t)*inv(i,q))
                    elif x:
                        for q,p in zip(N.dest,P[k]):L.charge();put(q,i,x*p)
            finally:A.close()
        M.stats["dense" if dense else "sparse"]+=1;return out
    finally:
        if h is not None:h.close()
        H.close()

def _direct(M,w,j,inv,mode):
    """General exact same-law procedure fallback. Streams actual
    target-compatible endpoint paths, no compiled continuation bank.
    Finite acyclic call nesting + positive outer delimiter length.
    Can be costly; resource refusal is not semantic exclusion."""
    L=M.L;H=Arena(L);n=len(w);Z=D(0);ONE=D(1);HALF=ONE/2;P=M.root;G=P.G;X=M.M.hierarchy;calls={(t,p):k for t,p,k in X.roots}
    h=None
    try:
        h=PrefixRows(M,w,j);H.add(n+1+3*len(calls));B=[Z]*(n+1);B[0]=ONE;out=Z
        T,DW=M.base.rows[j];t=tuple(D(x)/D(sum(T))for x in T);d=tuple(D(x)/D(sum(DW))for x in DW);delims=tuple(G.tok.words[k]for k in(G.source_delims if j==0 else G.query_delims))
        def leaf(i,s,root):
            k=M.leaf_key(s,root,mode)
            delta=h.seek(i);_,n0,r=M.row(k,delta,i);z=D(r)/D(n0)*HALF
            # Freeze complete finite match rows at launch, because
            # recursively yielded continuations can seek later prefix.
            T=Arena(L);Q=[]
            try:
                for q,v in M.matches(k,w,i,delta):T.add(2);Q.append((q,v))
                for q in range(i,n+1):L.charge();yield q,z;z*=HALF
                for q,v in Q:L.charge();yield q,D(v)/D(n0)*inv(i,q)
            finally:T.close()
        def cap(i,s,k,root):
            if k<0:yield from leaf(i,s,root);return
            U=X.lenses[k];a,b=U.tickets;total=a+b
            if a:
                p=D(a)/D(total)
                for q,z in leaf(i,s,root):yield q,p*z
            if b:
                delta=h.seek(i);R=M.child.alt_tickets(k);R=R if delta is None else tuple(a+delta.alts[k][j]for j,a in enumerate(R));p=D(b)/D(total)
                for A,v in zip(U.alternatives,R):
                    q=p*(D(v)/D(sum(R)))
                    for e0,z in form(i,A.template.gaps,A.template.signatures,A.calls,False):yield e0,q*z
        def form(i,A,S,J,root):
            def go(p,i,z):
                L.charge(1+len(A[p]));a=A[p]
                if not w.startswith(a,i):return
                q=i+len(a);z*=inv(i,q)
                if p==len(S):yield q,z;return
                for r,v in cap(q,S[p],J[p],root):
                    yield from go(p+1,r,z*v)
            yield from go(0,i,ONE)
        for i in range(n+1):
            if not B[i]:continue
            for k,A in enumerate(G.templates):
                J=tuple(calls.get((k,p),-1)if M.M.read_mask>>j&1 else -1 for p in range(len(A.namespaces)))
                for q,z in form(i,A.anchors,P.schemas[k],J,True):
                    z*=B[i]*t[k]
                    if q==n:out+=z*d[0]
                    else:
                        for a,p in zip(delims,d[1:]):
                            L.charge(1+len(a))
                            if w.startswith(a,q):r=q+len(a);B[r]+=z*p*inv(q,r)
        M.stats["direct"]+=1;return out
    except RecursionError as e:raise Refused("actual finite hierarchy procedure stack")from e
    finally:
        if h is not None:h.close()
        H.close()


