"""JRA1: portable recurrent graph operation with proper raw answer law.

Accepted JQG2 input predictor is byte-for-byte unchanged. Consume
actual chronological completed source AND observed query events, never
gold answer or hidden logical facts. Learned PGM templates/rewrite and
actual anonymous graph observers produce an answer signature; proper
old-relative literal-ticket row predicts full stopped answer. Unknown
signature explicit proper default. Actual append-only and prior-only
controls use same interface and independently fitted physical code.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from types import MappingProxyType
from causal_native_package import u,blob,Reader as Code,finish,index
from phase234_query_library import decode as decode_query
from phase194_joint_local import read_local
from joint_query_fixed_head import query_prefix
from learned_span_operations import SpanBank,Operation
from contextual_joint_codec import shared_schema,read_schema
from recurrent_raw_context import MemoryKeys,Memory,events
from persistent_graph_program import Program,Template,Step,Guard,_pat_wire,_pat_read
from persistent_incidence_memory import Spec
from persistent_incidence_rewrite import Rewrite
from raw_typed_answer import AnswerRow,compact_answer_wire,compact_answer_read
from latent_relation_head import NEUTRAL
from joint_latent_parse import Refused


@dataclass(frozen=True,order=True)
class Readout:
    pattern:int
    kind:int=0 # exact count, nonzero, >= actual threshold, == actual count
    value:int=0
    def __post_init__(self):
        if type(self.pattern)is not int or self.pattern<0 or self.kind not in(0,1,2,3)or type(self.value)is not int or self.value<0 or self.kind<2 and self.value:raise ValueError('actual finite graph answer observer')
    def apply(self,n):
        if self.kind==0:return n
        if self.kind==1:return int(bool(n))
        if self.kind==2:return int(n>=self.value)
        return int(n==self.value)
    def wire(self):return u(self.pattern)+bytes((self.kind,))+(u(self.value)if self.kind>=2 else b'')
    @classmethod
    def read(cls,R):
        p,t=R.uint(),R.raw(1)[0];return cls(p,t,R.uint()if t>=2 else 0)


def compact(K,reads):
    """Exact dead definition removal and shared typed template/rewrite
    renumbering. Actual route semantics plus every guard/readout pattern
    retained. No source-based state quotient or hidden observer loss.
    """
    P=K.program;T=tuple(dict.fromkeys(K.routes));U=set(r.pattern for r in reads);V=set()
    for i in T:
        for s in P.templates[i].steps:
            U.update(g.observer for g in s.guards)
            if s.tag==5:V.add(s.args[0])
    A=tuple(sorted(U));I={i:j for j,i in enumerate(A)};B=[];J={}
    for i in sorted(V):
        r=P.rewrites[i]
        if r not in B:B.append(r)
        J[i]=B.index(r)
    C=[];H={}
    for i in T:
        t=P.templates[i];R=[]
        for s in t.steps:
            G=tuple(Guard(I[g.observer],g.bindings,g.compare,g.value)for g in s.guards);a=(J[s.args[0]],s.args[1])if s.tag==5 else s.args;R.append(Step(s.tag,a,G))
        t=Template(t.arg_types,tuple(R),t.outputs)
        if t not in C:C.append(t)
        H[i]=C.index(t)
    Q=Program(P.spec,tuple(P.patterns[i]for i in A),tuple(B),tuple(C),P.modulus);R=tuple(Readout(I[r.pattern],r.kind,r.value)for r in reads)
    return MemoryKeys(K.schema,Q,tuple(H[i]for i in K.routes),()),R


def bank_wire(old,new):
    A=[]
    if old.wire()==new.wire():A.append(b'\0')
    if old.routes==new.routes and new.ops[:len(old.ops)]==old.ops:A.append(b'\2'+u(len(new.ops)-len(old.ops))+b''.join(o.wire()for o in new.ops[len(old.ops):]))
    A.append(b'\1'+blob(new.wire()));return min(A,key=lambda w:(len(w),w))


def bank_read(R,G,old):
    t=R.raw(1)[0]
    if t==0:return old
    if t==1:return SpanBank.read(R.blob(),G)
    if t==2:return SpanBank(G,old.ops+tuple(Operation.read(R)for _ in range(R.uint())),old.routes)
    raise ValueError('actual causal observer operation bank layout')


def program_wire(P):
    S=P.spec;return u(0 if P.modulus is None else P.modulus)+u(len(P.patterns))+b''.join(_pat_wire(p,S)for p in P.patterns)+u(len(P.rewrites))+b''.join(r.payload(S)for r in P.rewrites)+u(len(P.templates))+b''.join(t.wire(P)for t in P.templates)


def program_read(R,S):
    q=R.uint()or None;P=tuple(_pat_read(R,S)for _ in range(R.uint()));A=tuple(Rewrite.read_payload(R,S)for _ in range(R.uint()));X=Program(S,P,A,(),q);T=tuple(Template.read(R,X)for _ in range(R.uint()));return Program(S,P,A,T,q)


def signature(P,state,reads,L):
    return tuple(r.apply(P.observe(state,r.pattern,L))for r in reads)


def sig_wire(s,reads):
    if all(r.kind for r in reads):return sum(v<<i for i,v in enumerate(s)).to_bytes((len(reads)+7)//8,'little')
    return b''.join(map(u,s))


def sig_read(R,reads):
    if all(r.kind for r in reads):
        v=int.from_bytes(R.raw((len(reads)+7)//8),'little')
        if v>>len(reads):raise ValueError('actual zero observer code padding')
        return tuple((v>>i)&1 for i in range(len(reads)))
    return tuple(R.uint()for _ in reads)


class Model:
    def __init__(self,base,K,reads,default=NEUTRAL,rows=(),prior_only=False):
        self.base=bytes(base);self.old,self.oldbank,self.G,self.recipes,self.weights=decode_query(self.base);R=tuple(reads)
        if not isinstance(K,MemoryKeys)or K.schema.G.wire()!=self.G.wire()or K.schema.target_field!=2 or K.groups or type(prior_only)is not bool or not isinstance(default,AnswerRow)or any(not isinstance(r,Readout)or r.pattern>=len(K.program.patterns)for r in R):raise ValueError('actual fixed input recurrent answer program')
        self.K,self.reads=compact(K,R);self.default=default;self.prior_only=prior_only;_,A=read_local(self.old);self.answers=tuple(A[-1].answers if isinstance(A,tuple)else A.answers);self.I={y:i for i,y in enumerate(self.answers)};D={}
        for s,r in rows:
            s=tuple(s)
            if len(s)!=len(R)or any(type(v)is not int or v<0 or o.kind and v>1 for v,o in zip(s,R))or s in D or not isinstance(r,AnswerRow):raise ValueError('actual unique finite recurrent answer signature')
            D[s]=r
        if any(i>=len(self.answers)for r in (default,*D.values())for i,v in r.extra):raise ValueError('actual same strongest old answer dictionary')
        self.rows=tuple(sorted((s,r)for s,r in D.items()if r!=default));self.D=MappingProxyType(dict(self.rows))
    def body(self):
        K=self.K;S=K.schema;P=K.program;R=self.reads;n=len(self.answers)
        a=bank_wire(self.oldbank,S.bank)+shared_schema(S)+program_wire(P)+b''.join(map(u,K.routes))+bytes((int(self.prior_only),))+u(len(R))+b''.join(r.wire()for r in R)+compact_answer_wire(self.default,n)
        T=self.rows;q=u(len(T))+b''.join(sig_wire(s,R)for s,r in T);x=b'\0'+q+b''.join(compact_answer_wire(r,n)for s,r in T)
        B=tuple(sorted({r for s,r in T},key=lambda r:compact_answer_wire(r,n)));I={r:i for i,r in enumerate(B)};y=b'\1'+q+u(len(B))+b''.join(compact_answer_wire(r,n)for r in B)+b''.join(u(I[r])for s,r in T)
        return a+min((x,y),key=lambda z:(len(z),z))
    def wire(self):return b'JRA1'+self.base[4:]+self.body()
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'JRA1':raise ValueError('actual recurrent answer checkpoint')
        base=query_prefix(R);old,bank,G,D,t=decode_query(base);B=bank_read(R,G,bank);S=read_schema(R,G,B);P=program_read(R,Spec.from_schema(S));K=MemoryKeys(S,P,tuple(R.uint()for _ in S.routes),());p=R.raw(1)[0]
        if p not in(0,1):raise ValueError('actual recurrent prior/query dispatch')
        A=tuple(Readout.read(R)for _ in range(R.uint()));_,Z=read_local(old);n=len(Z[-1].answers if isinstance(Z,tuple)else Z.answers);d=compact_answer_read(R,n);k=R.raw(1)[0];C=tuple(sig_read(R,A)for _ in range(R.uint()))
        if k==0:T=tuple(compact_answer_read(R,n)for _ in C)
        elif k==1:
            B=tuple(compact_answer_read(R,n)for _ in range(R.uint()));T=tuple(B[index(R.uint(),len(B))]for _ in C)
        else:raise ValueError('actual recurrent answer row layout')
        M=cls(base,K,A,d,tuple(zip(C,T)),bool(p));finish(R,M.wire());return M
    def row(self,fields,L,*,mode='direct'):
        A=tuple(fields)
        if tuple(j for j,w in A)!=(0,1):raise ValueError('actual observed source and complete query before answer')
        if self.prior_only:A=A[:1]
        M=Memory(self.K,L,mode=mode)
        try:
            for e in events(self.K.schema,A,L):M.consume(e)
            s=signature(self.K.program,M.state,self.reads,L);return self.D.get(s,self.default)
        finally:M.close()
    def ratio(self,fields,y,By,L,*,mode='direct'):
        p=tuple(map(F,By))
        if len(p)!=2 or not 0<p[0]<=p[1]<=1:raise ValueError('actual complete strongest old answer target')
        r=self.row(fields,L,mode=mode);v=dict(r.extra).get(self.I.get(y,-1),0);a=F(r.reserve,r.total);b=F(v,r.total)
        return a+b/p[1],a+b/p[0]
