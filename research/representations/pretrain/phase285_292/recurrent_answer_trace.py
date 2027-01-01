"""Actual chronological source trace learner for tied PGM operation edits.

Self-adjusting/change-propagation replay is established prior art
(Acar et al. POPL02/TOPLAS06). Here the edited objects are shared
physical recurrent operations, their typed guards/rewrite definitions
and readout architecture, not merely input data. Exact immutable
DIRECT state + raw address aliases + next fresh ordinal determine
coalescence. Any changed future route is replayed; no baseline-only
state-dependent guard or newly activated operation shortcut.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from types import MappingProxyType
from time import monotonic
from causal_native_package import u,blob,index
from recurrent_raw_context import MemoryKeys,Memory,Event,events,append_templates,Offer,acquire
from persistent_graph_program import Program,Template,Step,Guard,_pat_wire
from persistent_incidence_memory import Spec
from rooted_pattern_contract import Pattern,Edge
from recurrent_answer_model import Readout,signature
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


@dataclass(frozen=True)
class Frame:
    token:object
    events:tuple
    prior_n:int


class Tape:
    """One actual decoded strictly pre-answer source+query event tape.
    No answer/target labels in provider construction or operation motif
    acquisition. Source owner retains input/old-law token externally.
    """
    def __init__(self,S,L,W,source_token):
        if S.target_field!=2 or source_token is None:raise ValueError('actual complete pre-answer event source')
        self.S=S;self.L=L;self.W=W;self.source_token=source_token;self.A=Arena(L);self.frames=[];self.sealed=False
    def close(self):self.frames.clear();self.A.close();self.sealed=False
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def add(self,fields,token):
        if self.sealed or token is None or tuple(j for j,w in fields)!=(0,1):raise ValueError('actual source+query observed before answer')
        A=[];n=0
        try:
            for e in events(self.S,fields,self.L):
                self.W.charge(1+len(e.values),kind='actual chronological causal operation tape');self.A.add(2+sum(1+len(w)for w in e.values));A.append(e)
                if self.S.routes[e.route].field==0:n+=1
            if any(self.S.routes[e.route].field!=(0 if i<n else 1)for i,e in enumerate(A)):raise AssertionError('actual source/query causal ordering')
            self.A.add(3);self.frames.append(Frame(token,tuple(A),n))
        except BaseException:self.close();raise
    def add_events(self,rows,token,*,source_verified=False):
        """Actual owner-acquired chronological decoded event tape;
        no duplicate raw parse. Caller binds the SAME complete source
        and actual schema/provider; validates local route/type/order.
        """
        if self.sealed or token is None or source_verified is not True:raise ValueError('actual immutable owner chronological tape receipt')
        A=[];n=0;q=False
        try:
            for e in rows:
                if not isinstance(e,Event):raise ValueError('actual typed recurrent event')
                r=self.S.routes[index(e.route,len(self.S.routes))]
                if len(e.values)!=len(r.ports)or any(type(w)is not bytes for w in e.values)or r.field not in (0,1)or q and r.field==0:raise ValueError('actual prior/source-query event chronology')
                q|=r.field==1;n+=int(r.field==0);self.W.charge(1+len(e.values),kind='actual immutable owner event tape bind');self.A.add(2+sum(1+len(w)for w in e.values));A.append(e)
            self.A.add(3);self.frames.append(Frame(token,tuple(A),n))
        except BaseException:self.close();raise
    def seal(self,n):
        if self.sealed or len(self.frames)!=n or not n:raise ValueError('actual full chronological frame extent')
        self.sealed=True;return self
    def offers(self,records):return acquire(self.S,(f.events for f in self.frames),self.L,records)
    def aggregate(self):
        return dict(frames=len(self.frames),events=sum(len(f.events)for f in self.frames),prior_events=sum(f.prior_n for f in self.frames),routes=tuple(sorted(Counter(e.route for f in self.frames for e in f.events).items())))


def pattern_of(S,rows,selected,*,alias=False):
    """Actual anonymous typed connected motif. All raw equal values
    shared by >=2 event occurrences become range-restricted variables;
    unique private ports are marginalized, not serialized literal names.
    Edge order reflects actual witness acquisition but observer counts
    full homomorphisms over every compatible actual graph occurrence.
    """
    V={i:tuple((p.namespace,w)for p,w in zip(S.routes[rows[i].route].ports,rows[i].values))for i in selected};C=Counter(v for R in V.values()for v in set(R));J={};A=[]
    for i in sorted(selected):
        R=V[i];D={};x=tuple(D.setdefault(v,len(D))for v in R)if alias else None
        T=tuple((j,J.setdefault(v,len(J)))for j,v in enumerate(R)if C[v]>=2);A.append(Edge(rows[i].route,T,x))
    P=Pattern(tuple(v[0]for v in J),tuple(A),());Spec.from_schema(S).check_pattern(P);return P


@dataclass(frozen=True)
class PatternOffer:
    pattern:object
    support:int # actual distinct source frames with acquisition witness
    occurrences:int
    bytes:int


def motif_offers(T,byte_cap,records,*,connected=True,alias=False,prior_patterns=True):
    """Actual input-only graph motifs from causal event incidence.
    Query-rooted expansion across ALL compatible source occurrences;
    arbitrary edge count only bounded by mandatory physical edge
    payload and actual resources. No all-pattern exclusion; support is
    witness priority, NOT an activation upper (homomorphisms may reuse
    one actual edge occurrence). On refusal keep complete earlier offers.
    """
    if not T.sealed or type(byte_cap)is not int or byte_cap<0 or type(records)is not int or records<1:raise ValueError('actual complete event tape and physical motif offer')
    S=T.S;L=T.L;W=T.W;spec=Spec.from_schema(S);A=Arena(L);D={};reason=None;frames=0
    def put(p,i):
        b=len(_pat_wire(p,spec))
        if b>byte_cap:return
        R=D.get(p)
        if R is None:
            if len(D)>=records:raise Refused('actual source-born motif records')
            A.add(3+b);R=[0,0,-1,b];D[p]=R
        R[1]+=1
        if R[2]!=i:R[0]+=1;R[2]=i
    try:
        for i,f in enumerate(T.frames):
            rows=f.events;V=tuple(frozenset((p.namespace,w)for p,w in zip(S.routes[e.route].ports,e.values))for e in rows);post=defaultdict(set)
            for j,R in enumerate(V):
                for c in R:post[c].add(j)
            for j,e in enumerate(rows):
                if prior_patterns or j>=f.prior_n:put(pattern_of(S,rows,(j,),alias=alias),i)
            if connected:
                # Every connected motif with >=2 distinct witness
                # edges has one link in EVERY edge: >=5B each in
                # actual payload (route, alias tag, count, port,var).
                # This lower is independent of variable renumbering.
                cap=byte_cap//5;Q=[];seen=set();B=Arena(L)
                try:
                    for j in range(f.prior_n,len(rows)):
                        z=frozenset((j,));B.add(2);seen.add(z);Q.append(z)
                    for X in Q:
                        if len(X)>=cap:continue
                        R=set().union(*(V[j]for j in X));N=set().union(*(post[c]for c in R)) if R else set()
                        for j in sorted(N-X):
                            if j>=f.prior_n:continue
                            W.charge(1+len(X),kind='actual query-connected causal motif expansion');Y=X|{j}
                            if Y in seen:continue
                            B.add(1+len(Y));seen.add(Y);Q.append(Y);put(pattern_of(S,rows,Y,alias=alias),i)
                finally:B.close()
            frames+=1
    except (Refused,WorkRefused,MemoryError)as e:reason=str(e)
    finally:A.close()
    R=tuple(sorted((PatternOffer(p,a,b,c)for p,(a,b,last,c)in D.items()),key=lambda r:(r.bytes,-r.support,-r.occurrences,_pat_wire(r.pattern,spec))))
    return R,dict(frames=frames,complete=reason is None,patterns=len(R),reason=reason)


def edited(K,offers):
    """Actual linked operation birth. Multiple offered route edits on
    one route form ONE newly defined atomic transaction with original
    raw append once, ordered pre/post instructions. This is explicitly
    NEW semantics (invalid linked guard/handle rolls back transaction),
    not an unjustified equivalence to separate existing transactions.
    The input-born owner offers have no private fresh/local outputs.
    Arbitrary full Program replacements remain direct replay fallback.
    """
    P=K.program;S=K.schema;T=list(P.templates);R=list(P.rewrites);routes=list(K.routes);D=defaultdict(list)
    for o in offers:
        if not isinstance(o,Offer):raise ValueError('actual source-born typed operation offer')
        D[o.route].append(o)
    for r,O in sorted(D.items()):
        base=append_templates(S)[r];before=[];after=[]
        for o in O:
            t=o.template
            if t.arg_types!=base.arg_types or t.outputs or t.fresh_count:raise Refused('general local-slot template composition requires explicit new Program')
            steps=list(t.steps);J=[i for i,s in enumerate(steps)if s==base.steps[0]]
            if len(J)!=1:raise Refused('actual offered operation lacks one original raw append')
            k=J[0]
            if o.rewrite is not None:
                if o.rewrite not in R:R.append(o.rewrite)
                z=R.index(o.rewrite);steps=[Step(s.tag,(z,s.args[1])if s.tag==5 else s.args,s.guards)for s in steps]
            before.extend(steps[:k]);after.extend(steps[k+1:])
        t=Template(base.arg_types,tuple(before)+base.steps+tuple(after))
        if t not in T:T.append(t)
        routes[r]=T.index(t)
    Q=Program(P.spec,P.patterns,tuple(R),tuple(T),P.modulus);return MemoryKeys(S,Q,tuple(routes),())


def route_laws(K):
    """Resolved actual semantic instruction identities, not physical
    reference integers. Guard Pattern and Rewrite definitions included;
    changes in code sharing/renumbering alone do not trigger replay.
    """
    P=K.program;R=[]
    for i in K.routes:
        t=P.templates[i];A=[]
        for s in t.steps:
            G=tuple((P.patterns[g.observer],g.bindings,g.compare,g.value)for g in s.guards);a=(P.rewrites[s.args[0]],s.args[1])if s.tag==5 else s.args;A.append((s.tag,a,G))
        R.append((P.modulus,t.arg_types,tuple(A),t.outputs))
    return tuple(R)


def same_state(M,S):return M.state==S.state and M.next==S.next and tuple(sorted(M.keys.items()))==S.keys


@dataclass(frozen=True)
class TraceResult:
    owner:object
    K:object
    reads:tuple
    rows:tuple
    prior_only:bool
    stats:dict


class Chart:
    """Actual baseline chronological direct snapshots. Optional full
    checkpoint state retention admitted from actual resources; fallback
    to exact frame replay if checkpoint capacity refuses. No unverified
    observer-summary migration under a changed operation bank.
    """
    def __init__(self,T,K,*,prior_only=False,checkpoints=True):
        if not T.sealed or K.schema.wire()!=T.S.wire()or K.schema.G.wire()!=T.S.G.wire()or K.schema.bank.wire()!=T.S.bank.wire()or K.groups:raise ValueError('actual same pre-answer recurrent source')
        self.T=T;self.K=K;self.L=T.L;self.W=T.W;self.prior_only=prior_only;self.A=Arena(self.L);self.snapshots=[];self.laws=route_laws(K);self.stats=Counter();self.cache=checkpoints
        if not checkpoints:return
        try:
            for f in T.frames:
                R=f.events[:f.prior_n]if prior_only else f.events;M=Memory(K,self.L,mode='direct');S=[]
                try:
                    q=M.snapshot(f.token);self.A.add(q.cells);S.append(q)
                    for e in R:
                        self.W.charge(1,kind='actual baseline chronological recurrent checkpoint');M.consume(e);q=M.snapshot(f.token);self.A.add(q.cells);S.append(q)
                    self.snapshots.append(tuple(S));self.stats['checkpoint_frames']+=1
                finally:M.close()
        except (Refused,WorkRefused,MemoryError)as e:
            self.snapshots.clear();self.A.close();self.cache=False;self.stats['checkpoint_refused']=1
            # No repeated baseline run; exact direct candidate replay
            # remains available with actual remaining owner resources.
    def close(self):self.snapshots.clear();self.A.close();self.cache=False
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def run(self,K,reads,*,observer=None):
        if K.schema.wire()!=self.T.S.wire()or K.schema.G.wire()!=self.T.S.G.wire()or K.schema.bank.wire()!=self.T.S.bank.wire()or K.groups:raise ValueError('actual same immutable event provider')
        A=tuple(reads);U=route_laws(K);changed={i for i,(a,b)in enumerate(zip(self.laws,U))if a!=b};out=[];stats=Counter();L=self.L;W=self.W;cache=self.cache and K.program.spec==self.K.program.spec
        for i,f in enumerate(self.T.frames):
            R=f.events[:f.prior_n]if self.prior_only else f.events;Q=tuple(j for j,e in enumerate(R)if e.route in changed);M=None
            try:
                if cache:
                    S=self.snapshots[i]
                    if not Q:state=S[-1].state;stats['unchanged_frames']+=1
                    else:
                        j=Q[0];stats['prefix_skips']+=j;M=Memory.restore(K,L,S[j],f.token,prefix_unchanged=True);h=0
                        while j<len(R):
                            W.charge(1,kind='actual dirty tied recurrent operation replay');M.consume(R[j]);j+=1;stats['replayed_events']+=1
                            while h<len(Q)and Q[h]<j:h+=1
                            if same_state(M,S[j]):
                                z=Q[h]if h<len(Q)else len(R)
                                if z>j:
                                    stats['coalesced_skips']+=z-j;M.close();M=Memory.restore(K,L,S[z],f.token,prefix_unchanged=True);j=z
                        state=M.state
                else:
                    M=Memory(K,L,mode='direct')
                    for e in R:W.charge(1,kind='actual exact recurrent frame replay fallback');M.consume(e);stats['replayed_events']+=1
                    state=M.state
                # Full observer tuple actual terminal graph. Callback
                # may read source query-bound addresses only if it
                # accepts complete actual snapshot/known frame; default
                # global anonymous graph observer needs no raw labels.
                if observer is None:
                    keys=S[-1].keys if cache and not Q else M.keys
                    z=signature(K.program,state,A,L,events=R,keys=keys,schema=K.schema)
                else:
                    snap=S[-1]if cache and not Q else M.snapshot(f.token);z=tuple(observer(K,snap,f,A,L))
                out.append(tuple(z));stats['frames']+=1
            finally:
                if M is not None:M.close()
        return TraceResult(self,K,A,tuple(out),self.prior_only,dict(stats,changed_routes=len(changed),cache=cache))
