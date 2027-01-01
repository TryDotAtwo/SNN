"""HRC1 proper causal hierarchical relational capture over strongest RCR1.

No hierarchical emission expansion or persistent child-frequency tables.
Selected HPR writer is only a paid deterministic source representation,
used to project actual prior completed raw block relations. A typed
reusable WRL operation reads latest actual prior anchors, composes
complete positive witness count rows, and augments one physical ROOT
capture role in the exact existing whole-field grammar.

At launch, prior witness row N,c_y is complete, including unmatched
outputs. New capture = (a*old + b*c_y)/(a+b*N), a>0,b>=0.
If old row total T,reserve r, integer combined total T*(a+b*N),
reserve a*r, old finite atom counts*a and new witness counts*b*T.
Zero b or empty relation row exactly old law. Old private END/byte
reserve, root template/outer delimiter/STOP and RCR context law unchanged.
All target-compatible raw paths marginalized by HGM's exact flat/direct
grammar kernel. No gold/target parser at actual launch.

Source-only eager packet: every position binds frozen prior graph row;
actual observable raw delimiter/final field completion advances graph
once. Live decoder instead writes on actual observed cuts and freezes
row versions per invocation. Pair-reset graph/anchors can be omitted at
next-pair boundary, no added persistent child frequency state.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from causal_native_package import Reader,u,blob,finish
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from hierarchical_role_lens import Hierarchy,RootProvider,Forest
from hierarchical_relation_provider import Provider,Read,Row
from hierarchical_relation_acquire import Plan
from deterministic_relation_program import Program,Operation,Clause,Call
from hierarchical_grammar_kernel import Model as GrammarModel,Adaptive as GrammarAdaptive,Compiler as GrammarCompiler,GLOBAL,CONTEXT

REL_GLOBAL=(-5,);REL_CONTEXT=(-6,)

@dataclass(frozen=True)
class Model:
    old:bytes # actual strongest RCR1 CP exactly once
    hierarchy:Hierarchy # neutral, dependency-projected writer
    plan:Plan
    tickets:tuple=(1,1) # old reserve and per-witness weight
    read_mask:int=3 # actual source/query capture reads
    mode:int=0 # linked, detached, direct same-route union, old neutral
    def __post_init__(self):
        if type(self.old)is not bytes or self.old[:4]!=b"RCR1"or not isinstance(self.hierarchy,Hierarchy)or not isinstance(self.plan,Plan)or type(self.tickets)is not tuple or len(self.tickets)!=2 or any(type(v)is not int or v<0 for v in self.tickets)or not self.tickets[0]or type(self.read_mask)is not int or self.read_mask not in range(4)or type(self.mode)is not int or self.mode not in range(4):raise ValueError("actual proper causal relational grammar")
        if any(l.tickets[1]for l in self.hierarchy.lenses):raise ValueError("actual semantic-only neutral writer, no emission expansion")
    def grammar(self):
        # Derived execution representation ONLY. No duplicate grammar
        # descriptor or child policy bytes in the portable HRC1 code.
        return GrammarModel(self.old,self.hierarchy,read_mask=0,write_mask=0,prefix=False)
    def bind(self):
        g=self.grammar();_,G,_=g.old_parts();P=RootProvider(G);self.hierarchy.bind(P);self.plan.check(P,self.hierarchy,root_only=True)
        return g,P
    def wire(self):return b"HRC1"+blob(self.old)+blob(self.hierarchy.wire())+blob(self.plan.wire())+b"".join(map(u,self.tickets))+bytes((self.read_mask,self.mode))
    @classmethod
    def read(cls,w,*,verify_old=None):
        R=Reader(w)
        if R.raw(4)!=b"HRC1":raise ValueError("actual portable HRC1")
        old=R.blob();h=Hierarchy.read(R.blob());g=GrammarModel(old,h,read_mask=0,write_mask=0,prefix=False);_,G,_=g.old_parts();P=RootProvider(G);q=Plan.read_wire(R.blob(),P,h);t=tuple(R.uint()for _ in range(2));m,d=R.raw(2);M=cls(old,h,q,t,m,d);M.bind();finish(R,M.wire())
        if verify_old is not None and verify_old(old)is not True:raise ValueError("actual old RCR/JPP causal decoder")
        return M

class Counts:
    """Exact nonnegative integer ring API for deterministic WRL
    criterion. No directed approximate count silently rounded.
    """
    zero=(0,0);one=(1,1)
    def __init__(self,L):self.L=L
    def number(self,x):
        z=F(x)
        if z.denominator!=1 or z<0:raise ValueError("actual nonnegative integer witness factor")
        n=int(z);self.L.charge()
        if self.L.bits is not None and n.bit_length()>self.L.bits:raise Refused("actual exact count limb cap")
        return n,n
    def bound(self,a,b):
        if a!=b:raise Refused("actual exact deterministic integer weight")
        return self.number(a)
    def add(self,a,b):return self.number(a[0]+b[0])
    def mul(self,a,b):
        cap=self.L.bits
        if cap is not None and a[0]and b[0]and a[0].bit_length()+b[0].bit_length()-1>cap:raise Refused("actual exact count product limb cap")
        return self.number(a[0]*b[0])

def direct(Plan0):
    """Same actual selected primitive route schema and formal input/
    output sorts, all directly compatible primitive rows, no joins.
    Proper stronger direct union on this schema, not all one-hop
    models or same-conditioned marginal of the composed row.
    """
    W=Plan0.program;q=Plan0.read;S=W.operations[q.operation].signature;V=tuple(range(len(S)))
    C=tuple(Clause(S,V,(Call(0,i,V),))for i,T in enumerate(W.spec.ports)if T==S)
    U=Program(W.spec,(Operation(S,C),));return U,Read(0,q.bindings,q.output)

class Compiler(GrammarCompiler):
    def __init__(self,M,P,j,L,target,context_sig,mode=0):
        self.target=target;super().__init__(M,P,j,L,mode=0,context_sig=context_sig)
    def leaf(self,s,d,root):
        if root and s==self.target:return self.node(2,REL_CONTEXT if s==self.context_sig else REL_GLOBAL,(d,))
        return super().leaf(s,d,root)

class Adaptive(GrammarAdaptive):
    def __init__(self,M,L,*,controls=(),owner_certified=False):
        if not isinstance(M,Model)or owner_certified is not True or type(controls)is not tuple or any(type(v)is not int or v not in range(4)for v in controls):raise ValueError("actual same relational source law/controls")
        g,P=M.bind();self.rel=M;self.controls=tuple(sorted({M.mode,*controls}));self.control=M.mode;self.provider=None;self.RH=None;self.rpending=None
        super().__init__(g,L,owner_certified=True)
        try:
            self.provider=Provider(self.root,M.hierarchy,M.plan.schema,L,owner_certified=True);self.RH=Arena(L);self.counts=Counts(L);self.direct_program,self.direct_read=direct(M.plan)
            self.rstats={"queries":0,"active":Counter(),"match_positions":Counter(),"max_row":0,"witnesses":0}
        except BaseException:self.close();raise
    def close(self):
        if self.provider is not None:self.provider.close();self.provider=None
        if self.RH is not None:self.RH.close();self.RH=None
        self.rpending=None;super().close()
    def frame(self):
        super().frame()
        try:self.provider.frame()
        except BaseException:self.valid=False;raise
    def _read(self,mode):
        p=self.rel.plan
        if mode==3 or not self.rel.tickets[1]:return Row(self.L)
        q,w=(self.direct_read,self.direct_program)if mode==2 else(p.read,p.program)
        self.rstats["queries"]+=1
        return self.provider.read_exact(q,w,self.counts,expected_sort=p.target[0],detached=mode==1)
    def prepare(self,w,j):
        super().prepare(w,j)
        if self.rpending is not None:
            if self.rpending[:2]!=(w,j):raise ValueError("actual same pending hierarchical relation field")
            return
        L=self.L;P=self.provider;M=self.rel;n=len(w);E={m:[]for m in self.controls if m!=3};start=0
        try:
            self.RH.add(2+len(w)+len(E));G=self.root.G;ds=frozenset(G.source_delims if j==0 else G.query_delims)
            # Exact actual byte tokenizer enforced by underlying RCR.
            ends=tuple(i for i,y in enumerate(w)if y in ds)+(n,)
            for end in ends:
                if M.read_mask>>j&1:
                    for m,O in E.items():
                        with self._read(m)as R:
                            N=R.total
                            if N:self.rstats["active"][m]+=1
                            self.rstats["max_row"]=max(self.rstats["max_row"],len(R.counts));self.rstats["witnesses"]+=N
                            for i in range(start,end+1):
                                X=tuple(R.matches(w,i));self.RH.add(3+2*len(X));O.append((N,X));self.rstats["match_positions"][m]+=int(bool(X))
                else:
                    for O in E.values():
                        for i in range(start,end+1):self.RH.add(1);O.append((0,()))
                # Actual prior graph updated ONLY after every launch
                # position in this observed complete block is bound.
                with Forest(self.root,M.hierarchy,w[start:end],L)as T:P.add(T)
                start=end+1
            if any(len(O)!=n+1 for O in E.values()):raise ArithmeticError("actual complete causal relation launch packet")
            self.rpending=(w,j,{m:tuple(O)for m,O in E.items()})
        except BaseException:self.valid=False;raise
    def update(self,w,j):
        try:
            super().update(w,j);self.RH.close();self.rpending=None
        except BaseException:self.valid=False;raise
    def relation_row(self,i):
        if self.rpending is None or not 0<=i<=len(self.rpending[0]):raise ValueError("actual frozen relation launch row")
        if self.control==3:return 0,()
        return self.rpending[2][self.control][i]
    def dynamic_row(self,k):return k in(REL_GLOBAL,REL_CONTEXT)or super().dynamic_row(k)
    def leaf_key(self,s,root,mode):
        if root and self.rel.read_mask>>self.rpending[1]&1 and s==self.rel.plan.target:return REL_CONTEXT if s==self.context_sig else REL_GLOBAL
        return super().leaf_key(s,root,mode)
    def _compiler(self,j,mode):
        k=j,mode
        if k not in self.compiled:
            target=self.rel.plan.target if self.rel.read_mask>>j&1 else None
            self.compiled[k]=Compiler(self.M,self.root,j,self.L,target,self.context_sig,mode)
        return self.compiled[k]
    def row(self,k,delta=None,pos=None):
        if k not in(REL_GLOBAL,REL_CONTEXT):return super().row(k,delta,pos)
        z=CONTEXT if k==REL_CONTEXT else GLOBAL;T,t,r=super().row(z,delta,pos);N,J=self.relation_row(pos);a,b=self.rel.tickets
        b=0 if self.control==3 else b
        D=t*(a+b*N);R=r*a
        if self.L.bits is not None and max(D.bit_length(),R.bit_length())>self.L.bits:raise Refused("actual proper combined capture denominator")
        return T,D,R
    def matches(self,k,w,i,delta=None):
        if k not in(REL_GLOBAL,REL_CONTEXT):yield from super().matches(k,w,i,delta);return
        z=CONTEXT if k==REL_CONTEXT else GLOBAL;_,t,r=super().row(z,delta,i);a,b=self.rel.tickets
        for q,n in super().matches(z,w,i,delta):yield q,a*n
        N,J=self.relation_row(i)
        if self.control!=3 and b:
            for q,n in J:self.L.charge();yield q,b*t*n
    def ratio(self,w,j,PL,PU,prec,lower,*,mode=None,route="auto"):
        self.control=self.rel.mode if mode is None else mode
        if self.control not in self.controls:raise ValueError("actual preadmitted same-state relation control")
        return super().ratio(w,j,PL,PU,prec,lower,mode=self.control,route=route)
    def additional_boundary_state(self):
        """No extra persistent state for both reset flags at actual
        completed input pair; graph discarded before any future read.
        Other lifetime modes require actual state codec owner."""
        if not self.valid or self.pending is not None or self.rpending is not None or self.phase!=0 or self.frame_open:raise ValueError("actual completed input pair snapshot")
        if not self.rel.plan.schema.graph_frame or not self.rel.plan.schema.anchor_frame:raise Refused("actual persistent relation state codec required")
        return b""
    def receipt(self):
        if not self.valid or self.rpending is not None:raise ValueError("actual completed source state")
        return dict(self.rstats,provider=self.provider.receipt(),named=self.L.receipt(),scope="same strongest RCR causal whole-field grammar + actual typed projected relation row; no reasoning quality claim")

