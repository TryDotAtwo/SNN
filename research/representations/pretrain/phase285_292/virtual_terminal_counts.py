"""Exact shared terminal match counts for single projected virtual births.

Actual scope: raw chronological append-only address memory, one decoded
projected rewrite operation preserving matching raw old occurrences and
adding only a distinct internal virtual route; no merge/retirement/guards
other than actual old-port == current-argument link. Repeated triggers
and duplicate old/new/raw target occurrences retain multiplicity.
All terminal match motifs join every virtual projected port to its
actual final raw target route projection, without additional bindings.

No targets/answers/raw provider replay. Exact source tape counts only.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from causal_native_package import index
from causal_join_emitter import add,mul
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused
from latent_rule_provenance import Arena
from projected_virtual_relations import Offer
from persistent_incidence_memory import Spec

class Trie:
    def __init__(self):self.children=[{}];self.ends=[[]]
    def add(self,refs,i,t):
        n=0
        for p in refs:
            q=self.children[n].get(p)
            if q is None:
                q=len(self.children);self.children[n][p]=q;self.children.append({});self.ends.append([])
            n=q
        self.ends[n].append((i,t))

@dataclass(frozen=True)
class Group:
    old:int
    old_port:int
    trigger_port:int
    trie:object

class Plan:
    def __init__(self,S,offers,decoded=None):
        self.S=S;self.offers=tuple(offers);self.readouts=[];self.targets=[];target={};G={};self.old_ports=defaultdict(set);self.target_routes=defaultdict(list)
        if decoded is not None and len(decoded)!=len(self.offers):raise ValueError("actual complete decoded virtual candidate bank")
        for i,o in enumerate(self.offers):
            if not isinstance(o,Offer):raise ValueError("actual source-derived virtual offer")
            k=o.key;C=o.construct(S);P=o.match_pattern(S,C.virtual_route)
            self.readouts.append(None if decoded is None else self._verify(decoded[i],o,C,P))
            x=k.target,k.projection;t=target.get(x)
            if t is None:
                t=len(self.targets);target[x]=t;self.targets.append(x);self.target_routes[k.target].append((t,k.projection))
            z=k.trigger,k.old,k.old_port,k.trigger_port;T=G.get(z)
            if T is None:T=Trie();G[z]=T
            T.add(k.origins,i,t);self.old_ports[k.old].add(k.old_port)
        self.groups=defaultdict(list)
        for (r,o,i,j),T in G.items():self.groups[r].append(Group(o,i,j,T))
        self.group_count=len(G);self.trie_nodes=sum(len(t.children)for t in G.values())
    def _verify(self,D,o,C,P):
        """Optional actual decoded full-law structural bind. D is
        decoded answer Model or (MemoryKeys,Readout). Same semantic raw routes,
        shared template definitions and one sole virtual operation.
        Additional guard/other rewrite/bound observer must use generic
        actual PGM fallback, never assume this fast path."""
        if hasattr(D,"K")and hasattr(D,"reads"):
            if D.prior_only or len(D.reads)!=1 or D.reads[0].bindings:raise ValueError("actual full terminal unbound match readout")
            K=D.K;readout=D.reads[0];j=readout.pattern
        else:
            K,readout=D
            if readout.bindings:raise ValueError("actual unbound terminal match readout")
            j=readout.pattern
        X=K.program;S=self.S
        if K.schema.wire()!=S.wire()or K.schema.G.wire()!=S.G.wire()or K.schema.bank.wire()!=S.bank.wire()or X.spec!=C.spec or X.rewrites!=(C.rewrite,)or X.patterns[index(j,len(X.patterns))]!=P:
            raise ValueError("actual exact single virtual match candidate")
        E=C.program(S,X.patterns,X.modulus)
        if len(K.routes)!=len(S.routes)or any(X.templates[index(r,len(X.templates))]!=E.templates[i]for i,r in enumerate(K.routes)):
            raise ValueError("actual same raw append/virtual transition law")
        return X.modulus,readout

def _increment(D,k,n,L,A,cells):
    x=D.get(k,0);y=add(x,n,L)
    if not x:A.add(cells+(y.bit_length()+7)//8)
    else:
        z=(y.bit_length()+7)//8-(x.bit_length()+7)//8
        if z:A.add(z)
    D[k]=y

def frame(P,events,L,W=None):
    """Shared exact single frame. The final raw projection histogram
    includes every actual occurrence, even before a later virtual
    birth, because observer is terminal. Chronological old postings
    update ONLY after all current trigger uses."""
    if type(events)is not tuple:raise ValueError("actual complete immutable frame event tuple")
    S=P.S;A=Arena(L);H=[{}for _ in P.targets];posts={};V=[0]*len(P.offers);R=Counter()
    try:
        A.add(len(H)+len(V))
        for e in events:
            r=S.routes[index(e.route,len(S.routes))]
            if len(e.values)!=len(r.ports)or any(type(w)is not bytes for w in e.values):raise ValueError("actual chronological typed event")
            if W is not None:W.charge(1+len(e.values),kind="actual virtual terminal target projection")
            for t,J in P.target_routes.get(e.route,()):
                L.charge(1+len(J));z=tuple(e.values[j]for j in J)
                _increment(H[t],z,1,L,A,1+len(z));R["target_rows"]+=1
        for e in events:
            r=e.route;X=e.values;R["events"]+=1
            for g in P.groups.get(r,()):
                k=g.old,g.old_port,X[g.trigger_port];D=posts.get(k)
                if not D:continue
                R["trigger_groups"]+=1
                for Y,c in D.items():
                    R["linked_distinct_old_rows"]+=1;R["linked_occurrences"]+=c
                    if W is not None:W.charge(1,kind="actual virtual linked old/current pair")
                    T=g.trie;Q=[(0,())]
                    while Q:
                        n,z=Q.pop();L.charge();R["trie_visits"]+=1
                        for i,t in T.ends[n]:
                            L.charge();h=H[t].get(z,0);R["terminal_lookups"]+=1
                            if h:V[i]=add(V[i],mul(c,h,L),L)
                        for p,j in T.children[n].items():
                            L.charge();v=Y[p.index]if p.kind==0 else X[p.index]
                            Q.append((j,z+(v,)))
            # Same typed raw value implies same actual live handle under
            # declared append-only provider; old route/link type fixed.
            for j in P.old_ports.get(r,()):
                k=r,j,X[j];D=posts.get(k)
                if D is None:A.add(3);D={};posts[k]=D
                _increment(D,X,1,L,A,1+len(X));R["old_postings"]+=1
        return tuple(V),dict(R)
    finally:A.close()

@dataclass(frozen=True)
class Panel:
    source_token:object
    offers:tuple
    rows:tuple # raw integer counts in completed frame rows, candidate order
    readouts:tuple # actual decoded (modulus,Readout) or None
    complete:bool
    frames:int
    receipt:dict
    reason:object
    def values(self,i,modulus=None):
        index(i,len(self.offers))
        if modulus is not None and(type(modulus)is not int or modulus<2):raise ValueError("actual model residue")
        return tuple(r[i]if modulus is None else r[i]%modulus for r in self.rows)
    def observed_values(self,i):
        x=self.readouts[index(i,len(self.offers))]
        if x is None:raise ValueError("actual decoded readout identity not bound")
        q,r=x;return tuple(r.apply(v)for v in self.values(i,q))

def evaluate(T,offers,decoded=None):
    """Actual already sealed recurrent_answer_trace.Tape, full immutable
    source identity, no old-probability/candidate target acquisition.
    Resource partial rows explicit; caller grants perfect unknown upper
    if needed, never assumes remaining counts zero. Returned panel owned
    by caller; no semantic runtime/model run by this source adapter."""
    if not T.sealed:raise ValueError("actual sealed complete chronological source tape")
    P=Plan(T.S,offers,decoded);L=T.L;W=T.W;A=Arena(L);rows=[];R=Counter();reason=None
    try:
        A.add(len(P.offers)+P.trie_nodes+len(P.targets))
        for f in T.frames:
            V,Q=frame(P,f.events,L,W);A.add(1+sum(1+(c.bit_length()+7)//8 for c in V));rows.append(V);R.update(Q)
    except (Refused,WorkRefused,MemoryError)as e:reason=str(e)or type(e).__name__
    finally:A.close()
    return Panel(T.source_token,P.offers,tuple(rows),tuple(P.readouts),len(rows)==len(T.frames),len(T.frames),dict(R,groups=P.group_count,trie_nodes=P.trie_nodes,target_projections=len(P.targets),completed=len(rows),candidates=len(P.offers)),reason)

