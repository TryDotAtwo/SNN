"""Source-born complete positive direct/two-hop hierarchical path offers.

Only actual completed Forest observations. Before inserting current
block, inspect its already observed target values for candidate ACQUISITION.
Latest unary physical role path anchors and actual prior binary path
projections supply inverse postings. Enumerate all POSITIVE witnessed
direct x->y and composed x->z->y offers in this declared menu, retaining
true occurrence multiplicity and the full unmatched current row total.
No canonical-target access by the eventual predictive runtime.

Novel composed evidence means SAME actual typed anchor x and target y
had no direct edge in ANY declared prior binary projection; this is not
novel raw-word support or likelihood against the old language. Positive
hit uses only, all actual misses and ambiguous grammar paths still
need separate exact proper raw source scoring. Parent outputs can use
neutral HPR writer only, projecting away unused descendant calls.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from causal_native_package import Reader,u,blob,finish
from latent_rule_provenance import Arena
from hierarchical_role_lens import Hierarchy,Lens,Alternative,RootProvider
from hierarchical_relation_provider import Path,Projection,Schema,Read,RawValue as Value
from joint_latent_parse import Refused
from point_role_writer import _sig,_sw,_sr

def paths(T):
    """All actual root and descendant physical mention paths."""
    V=[]
    for m in T.mentions:
        if m.parent<0:p=Path(m.port)
        else:
            q=V[m.parent];p=Path(q.root,q.steps+((T.mentions[m.parent].alternative,m.port),))
        V.append(p)
    return tuple(V)

@dataclass(frozen=True)
class Candidate:
    target:tuple # actual emitted content role signature
    anchor:Projection # unary latest observed prior path
    left:Projection # actual ordered binary relation
    right:object=None # optional second actual ordered binary relation
    def __post_init__(self):
        if not isinstance(self.anchor,Projection)or len(self.anchor.paths)!=1 or not isinstance(self.left,Projection)or len(self.left.paths)!=2 or self.right is not None and(not isinstance(self.right,Projection)or len(self.right.paths)!=2):raise ValueError("actual finite observed path query")
        _sig(self.target)
    def wire(self):return _sw(self.target)+self.anchor.wire()+self.left.wire()+bytes((self.right is not None,))+(b""if self.right is None else self.right.wire())
    @classmethod
    def read(cls,w):
        R=Reader(w);s=_sr(R);a=Projection.read(R);l=Projection.read(R);b=R.raw(1)[0]
        if b not in(0,1):raise ValueError("actual optional composed relation")
        M=cls(s,a,l,Projection.read(R)if b else None);finish(R,M.wire());return M
    def writer_schema(self,P,H,*,prune=True):
        # Lightweight actual physical writer/route selection. No
        # WRL imports until runtime materialization.
        Q=tuple(dict.fromkeys((self.anchor,self.left)+(()if self.right is None else(self.right,))))
        S=Schema(Q,True,True)
        if prune:
            if self.target not in {s for row in P.schemas for s in row}:raise ValueError("writer dependency projection requires actual root output, not removed child emitter")
            H=project_writer(P,H,Q)
        Z=S.types(P,H);x,z=Z[Q.index(self.left)]
        if Z[Q.index(self.anchor)]!=(x,):raise ValueError("actual typed anchor/first relation")
        if self.right is None:y=z
        else:
            z0,y=Z[Q.index(self.right)]
            if z0!=z:raise ValueError("actual typed composition middle identity")
        if y!=self.target[0]:raise ValueError("actual target identity sort")
        return H,S
    def materialize(self,P,H,*,prune=True):
        from deterministic_relation_program import Program,Operation,Clause,Call
        H,S=self.writer_schema(P,H,prune=prune);Q=S.routes
        Z=S.spec(P,H);x,z=Z.ports[Q.index(self.left)]
        if Z.ports[Q.index(self.anchor)]!=(x,):raise ValueError("actual typed anchor/first relation")
        if self.right is None:
            y=z;C=Clause((x,y),(0,1),(Call(0,Q.index(self.left),(0,1)),))
        else:
            z0,y=Z.ports[Q.index(self.right)]
            if z0!=z:raise ValueError("actual typed composition middle identity")
            C=Clause((x,z,y),(0,2),(Call(0,Q.index(self.left),(0,1)),Call(0,Q.index(self.right),(1,2))))
        if y!=self.target[0]:raise ValueError("actual target identity sort")
        W=Program(Z,(Operation((x,y),(C,)),));R=Read(0,((0,Q.index(self.anchor),0),),1)
        return H,Plan(self.target,S,W,R)

@dataclass(frozen=True)
class Plan:
    target:tuple
    schema:Schema
    program:object
    read:Read
    def wire(self):return b"HRQ1"+_sw(self.target)+blob(self.schema.wire())+blob(self.program.wire())+self.read.wire()
    def check(self,P,H,*,root_only=True):
        Z=self.schema.spec(P,H);H.check_sig(self.target);self.read.check(Z,self.program,self.target[0])
        if root_only and self.target not in{q for row in P.schemas for q in row}:raise ValueError("actual emitted root capture scope")
        return self
    @classmethod
    def read_wire(cls,w,P,H,*,root_only=True):
        R=Reader(w)
        if R.raw(4)!=b"HRQ1":raise ValueError("actual learned causal path read")
        from deterministic_relation_program import Program
        y=_sr(R);S=Schema.read(R.blob(),P,H);W=Program.read(R.blob(),S.spec(P,H));M=cls(y,S,W,Read.read(R));M.check(P,H,root_only=root_only);finish(R,M.wire());return M

def project_writer(P,H,Q):
    """Exact dependency projection for deterministic SEMANTIC writes
    observed only through Q. Retain every ordered alternative template
    of a demanded lens (first unique-match selection must not change);
    prune only unused recursive calls and root callers. This is NOT
    neutral for an emitter/consumer reading the removed descendants.
    All expansion tickets off: use as observed source key projection.
    """
    H.bind(P);root={(t,j):k for t,j,k in H.roots};R=set();E=set();V=set()
    for r in Q:
        for p in r.paths:
            p.signature(P,H,r.template)
            if not p.steps:continue
            key=r.template,p.root;k=root[key];R.add(key);V.add(k)
            for q,(a,j) in enumerate(p.steps):
                l=H.lenses[k];x=l.alternatives[a]
                if q+1<len(p.steps):
                    E.add((k,a,j));k=x.calls[j]
                    if k<0:raise ValueError("actual descendant call dependency")
                    V.add(k)
    I=tuple(sorted(V));J={k:j for j,k in enumerate(I)};L=[]
    for k in I:
        l=H.lenses[k];A=[]
        for i,a in enumerate(l.alternatives):
            C=tuple(J[j]if(k,i,p)in E else -1 for p,j in enumerate(a.calls))
            A.append(Alternative(a.template,C))
        L.append(Lens(l.parent,tuple(A),(1,0)))
    # Existing actual content labels remain, with unused high label
    # domain trimmed only to actual surviving physical declarations.
    types=max([P.types]+[1+j for l in L for s in (l.parent,*(s for a in l.alternatives for s in a.template.signatures))for j in s[1]])
    X=Hierarchy(types,tuple(L),tuple(sorted((t,j,J[root[t,j]])for t,j in R)));X.bind(P)
    # Validate actual path physical signature preserved exactly.
    for r in Q:
        if r.signatures(P,H)!=r.signatures(P,X):raise ArithmeticError("actual projected lens path signature")
    return X

@dataclass
class Evidence:
    hits:int=0
    novel:int=0
    strict_novel:int=0
    hit_witnesses:int=0
    all_witnesses_on_hit_uses:int=0
    def add(self,h,n,novel,strict,L):
        if not 0<h<=n:raise ArithmeticError("actual positive complete witness evidence")
        z=self.hit_witnesses+h;t=self.all_witnesses_on_hit_uses+n
        if L.bits is not None and max(z.bit_length(),t.bit_length())>L.bits:raise Refused("actual source evidence integer limb cap")
        self.hits+=1;self.novel+=int(novel);self.strict_novel+=int(strict);self.hit_witnesses=z;self.all_witnesses_on_hit_uses=t

class Acquisition:
    """Frame-local actual graph for complete offered positive evidence.
    All-miss unseen candidates not enumerated. Actual resource refusal
    is fail-stop unresolved, never zero support. No target path mask.
    """
    def __init__(self,P,H,L,*,parent_only=True,owner_certified=False):
        if not isinstance(P,RootProvider)or not isinstance(H,Hierarchy)or type(parent_only)is not bool or owner_certified is not True:raise ValueError("actual chronological observed source owner")
        H.bind(P);self.P=P;self.H=H;self.L=L;self.parent_only=parent_only;self.PH=Arena(L);self.GH=Arena(L);self.valid=True;self.evidence={};self.targets=Counter();self.incoming={};self.outgoing={};self.totals={};self.latest={};self.events=0;self.frames=0;self.nmentions=0;self.edge_occurrences=0;self.sealed=False
    def close(self):self.valid=False;self.evidence.clear();self.targets.clear();self.incoming.clear();self.outgoing.clear();self.totals.clear();self.latest.clear();self.PH.close();self.GH.close()
    def frame(self):
        if not self.valid or self.sealed:raise ValueError("actual live source acquisition")
        self.incoming.clear();self.outgoing.clear();self.totals.clear();self.latest.clear();self.GH.close();self.frames+=1
    def _route_cells(self,r):return 2+sum(2+2*len(p.steps)for p in r.paths)
    def _edge(self,r,x,y):
        H=self.GH;L=self.L;L.charge()
        if y not in self.incoming:H.add(2+y.cells);self.incoming[y]={}
        U=self.incoming[y];k=r,x
        if k not in U:H.add(2+self._route_cells(r)+x.cells);U[k]=0
        U[k]+=1
        k=x,r
        if k not in self.outgoing:H.add(3+x.cells+self._route_cells(r));self.outgoing[k]={};self.totals[k]=0
        U=self.outgoing[k]
        if y not in U:H.add(2+y.cells);U[y]=0
        U[y]+=1;self.totals[k]+=1;self.edge_occurrences+=1
    def _total(self,x,l,r):
        if r is None:return self.totals.get((x,l),0)
        z=0
        for v,c in self.outgoing.get((x,l),{}).items():
            self.L.charge();z+=c*self.totals.get((v,r),0)
        if self.L.bits is not None and z.bit_length()>self.L.bits:raise Refused("actual complete source query witness count")
        return z
    def _target(self,s,y,A):
        # A is prior latest anchor projections grouped by actual value.
        H=Arena(self.L);L=self.L;D={};N={};U=self.incoming.get(y,{})
        try:
            direct={x for (r,x),c in U.items()};H.add(len(direct))
            def put(a,l,r,x,z,h,strict):
                key=Candidate(s,a,l,r);o= D.get(key)
                if o is None:
                    H.add(8+self._route_cells(a)+self._route_cells(l)+(0 if r is None else self._route_cells(r)))
                    o=(x,0,False);D[key]=o
                v=o[1]+h
                if L.bits is not None and v.bit_length()>L.bits:raise Refused("actual positive source hit witnesses")
                D[key]=(x,v,o[2]or strict)
            for (r,x),c in U.items():
                L.charge()
                for a in A.get(x,()):put(a,r,None,x,x,c,False)
                for (l,v),d in self.incoming.get(x,{}).items():
                    L.charge()
                    for a in A.get(v,()):put(a,l,r,v,x,c*d,v!=x and x!=y)
            for k,(x,h,strict) in D.items():
                L.charge();n=self._total(x,k.left,k.right);novel=k.right is not None and x not in direct
                if k not in self.evidence:self.PH.add(8+len(k.wire()));self.evidence[k]=Evidence()
                self.evidence[k].add(h,n,novel,novel and strict,L)
        finally:H.close()
    def add(self,T):
        if not self.valid or self.sealed or not T.valid or T.program!=self.H or T.root_token!=self.P.token:raise ValueError("actual same completed hierarchy")
        H=Arena(self.L);L=self.L
        try:
            P=paths(T);A=defaultdict(list)
            for r,v in self.latest.items():H.add(2);A[v].append(r)
            Q=[]
            for m,p in zip(T.mentions,P):
                s=m.sig;v=Value(s[0],T.value(m.ident));r=Projection(T.template,(p,));H.add(v.cells+self._route_cells(r));Q.append((m,p,r,v))
            for m,p,r,v in Q:
                if self.parent_only and m.parent>=0:continue
                if m.sig not in self.targets:self.PH.add(3+len(m.sig[1]))
                self.targets[m.sig]+=1;self._target(m.sig,v,A)
            # No current target enters ANY prior posting until all
            # event acquisition above has completed.
            for m,p,r,v in Q:
                for m0,q,r0,w in Q:self._edge(Projection(T.template,(p,q)),v,w)
            for m,p,r,v in Q:
                old=self.latest.get(r);n=2+self._route_cells(r)+v.cells
                self.GH.add(n);self.latest[r]=v
                if old is not None:self.GH.drop(2+self._route_cells(r)+old.cells)
            self.events+=1;self.nmentions+=len(Q)
        except BaseException:self.valid=False;raise
        finally:H.close()
    def seal(self,expected_events,expected_frames):
        if not self.valid or self.events!=expected_events or self.frames!=expected_frames:raise ValueError("actual complete declared source acquisition extent")
        self.sealed=True;return self.receipt()
    def receipt(self):
        # Partial resource refusal is explicitly incomplete; retained
        # evidence rows witnessed before refusal remain lower evidence.
        D=self.evidence
        return dict(events_completed=self.events,frames=self.frames,mentions=self.nmentions,edge_occurrences=self.edge_occurrences,target_roles=len(self.targets),offers=len(D),direct=sum(k.right is None for k in D),composed=sum(k.right is not None for k in D),novel=sum(bool(v.novel)for v in D.values()),complete=self.valid and self.sealed,valid=self.valid,scope="positive canonical acquisition witnesses only; no actual whole-field likelihood or all-WRL exclusion")

