"""General affine fresh-prompt exposure packet/consumer.
New source, does not change frozen semantic_prompt evaluator.
"""
from fractions import Fraction as F
from collections import defaultdict
from time import perf_counter
from semantic_prompt_packet import Compiler as C0,Trie,encq,Refused
from raw_semantic_deploy import Semantic
from raw_lexical_odds import put
from raw_record_schema import field
class Compiler(C0):
    def __init__(self,wire,candidates=None):
        super().__init__(wire)
        if candidates is not None:self.T=Trie(candidates)
        self.root_Z=None
    def all_rows(self,p,deadline):
        Z,meta=self.M.contexts(p,deadline)
        if Z is None:raise Refused(meta)
        if self.root_Z is None:self.root_Z=tuple(Z)
        V=self.M.laws(Z)
        if len(V)!=len(Z)or perf_counter()>=deadline:raise Refused("semantic law/deadline")
        R=defaultdict(list)
        for (t,d,f),q in zip(Z,V):
            q=tuple(map(F,q))
            if not 0<=t<=len(p)or len(q)!=len(self.M.A)or min(q)<0 or sum(q)!=1:raise ValueError("proper causal onset")
            R[t].append(q)
        return {t:tuple(sum(x[j]for x in v)/len(v)for j in range(len(self.M.A)))for t,v in R.items()},meta
    def compile(self,prompt,deadline=float('inf')):
        self.root_Z=None
        return super().compile(prompt,deadline)
    def packet(self,cases):
        cases=tuple(cases);a,b=self.M.gate
        w=bytearray(b'SPA1'+field(self.M.base)+put(a)+put(b)+put(len(self.M.A)))
        for s in self.M.A:w+=field(s)
        w+=put(len(self.T.words))
        for s in self.T.words:w+=field(s)
        w+=put(len(cases))
        for c in cases:
            w+=field(c.prompt)
            for R in(c.pre,c.branch):
                w+=put(len(R));last=-1
                for i,q in R:
                    if not last<i or len(q)!=len(self.M.A)or min(q)<0 or sum(q)!=1:raise ValueError("proper ordered offer")
                    last=i;w+=put(i)
                    for p in q:w+=encq(p)
        return bytes(w)
class Heads:
    """Shared descriptor extraction for frozen alternative semantic heads.
    Base, parser, native word bank and candidate set must coincide exactly.
    No raw body/target labels from this module; caller provides causal prefix.
    """
    def __init__(self,wires,candidates=None):
        wires=tuple(wires)
        if not wires:raise ValueError("heads")
        self.C=Compiler(wires[0],candidates);self.M=tuple(Semantic(w)for w in wires)
        key=lambda m:(m.base,m.C.pack(),m.A,m.S)
        if len({key(m)for m in self.M})!=1:raise ValueError("incompatible heads/causal context")
    def rows(self,prompt,deadline=float('inf')):
        # Guard branch eligibility using one actual causal compiler.
        case=self.C.compile(prompt,deadline)
        if case.pre or any(k!=0 for k,q in case.branch):return None,dict(guard=False)
        Z=self.C.root_Z
        # Only actual prompt-root contexts; same eligibility across head
        # kinds because the semantic label alphabet+parser is fixed.
        Q=[z for z in Z if z[0]==len(prompt)];out=[(self.M[0].gate,dict(case.branch).get(0))]
        for m in self.M[1:]:
            if not Q:out.append((m.gate,None));continue
            v=tuple(tuple(map(F,q))for q in m.laws(Q))
            if len(v)!=len(Q)or any(len(q)!=len(m.A)or min(q)<0 or sum(q)!=1 for q in v):raise ValueError("proper semantic head")
            out.append((m.gate,tuple(sum(q[j]for q in v)/len(v)for j in range(len(m.A)))))
        if perf_counter()>=deadline:raise Refused("head law deadline")
        return tuple(out),dict(guard=True,contexts=len(Q),native_active=bool(Q))
def endpoint(x,s=None):
    if isinstance(x,list):return F(int(x[0]),int(x[1]))
    if s is None:raise ValueError("directed endpoint selected")
    m=x[s+'_m'];e=x[s+'_e'];return F(m<<e)if e>=0 else F(m,1<<-e)
def response(exposure,q,gate,side=None,complete=False):
    """Combine exact/interval endpoint exposures by positive arithmetic.
    q=None means native activation unavailable (pure ordinary).
    For interval exposure use same side throughout; all terms positive.
    Does not silently normalize overlapping candidate cylinders.
    """
    a,b=map(F,gate)
    if a<=0 or b<0:raise ValueError("proper gate")
    g=b/(a+b)
    if q is not None:
        q=tuple(map(F,q))
        if not exposure['active'] or len(q)!=exposure['native_width'] or min(q)<0 or sum(q)!=1:raise ValueError("proper active native PMF")
    elif exposure['active']:
        # A different model may not silently change activation; gate0 is
        # explicit if user wants base comparison with proper root row.
        raise ValueError("active exposure requires proper native row")
    f=lambda z:endpoint(z,side)
    A=f(exposure['launch_boundary']);out=[]
    x='pending_complete'if complete else'pending';y='boundary_complete'if complete else'boundary'
    for r in exposure['rows']:
        if r is None:out.append(None);continue
        U=f(r[x]);V=f(r[y]);base=U+V
        if q is None:native=base
        else:
            if any(j>=len(q)for j,c,d in r['native']):raise ValueError("native class width")
            H=sum((q[j]*f(d if complete else c)for j,c,d in r['native']),F(0))
            native=U+(1-g)*V+A*g*H
        out.append((base,native))
    return tuple(out)
def modes(lo,hi,k=1):
    if len(lo)!=len(hi)or any(x is None or y is None for x,y in zip(lo,hi)):raise ValueError("all candidate bounds required")
    l=max(x[k]for x in lo)
    return tuple(j for j,x in enumerate(hi)if x[k]>=l)

