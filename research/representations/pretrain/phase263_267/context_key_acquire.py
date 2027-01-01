"""Source-born typed contraction feature synthesis from actual incidence.

Every candidate feature arises from an actual first differing local
refinement profile, not a predefined logical relation or source label.
A profile coordinate is a variable-arity contraction of earlier
predicate operations; recursively compile only needed predicates and
share actual physical expression DAG. This is a finite proposal
mechanism (greedy separation, actual CP final price), not all-operation
or minimal-circuit exclusion. Desired key classes are proposals from
raw query/answer objective, never supplied internal truth labels.

Global source colors are analysis IDs only. The emitted program is
entirely typed namespace, edge-count/product, equality and shared
finite algebra operations on actual prior context. Unknown contexts
have explicit portable modular semantics, not a training lookup.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from types import MappingProxyType
from causal_native_package import u,Reader as Code,finish
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


def color_id(w):
    R=Code(w);c=R.uint();finish(R,u(c));return c


@dataclass(frozen=True)
class Feature:
    round:int
    coordinate:tuple # ns if round0; actual route/out/alias/prior colors otherwise


@dataclass(frozen=True)
class Offer:
    program:object
    labels:object # conceptual analysis color -> desired/actual int label
    features:tuple
    stats:dict


@dataclass(frozen=True)
class BankOffer:
    program:object
    groups:tuple # actual group -> output index slice
    labels:object
    features:tuple
    stats:dict


class Compiler:
    """Actual complete graph+refinement history and physical Builder.
    Reuse exact profile/representative charts across source-born
    desired partitions (new Builder may be supplied for a clean CP).
    """
    def __init__(self,G,C,Builder,*,modulus=None):
        C.check(G)
        if not C.history or len(C.history)!=C.rounds+1 or C.history[-1]!=C.colors:raise Refused('actual retained complete refinement provenance required')
        self.G=G;self.C=C;self.L=G.L;self.W=G.W;self.A=Arena(self.L);self.Builder=Builder;self.B=None;self.profiles={};self.predicates={};self.features={};self.reps=[];self.children=[];self.parent=[];self.stats=Counter()
        max_degree=max(map(len,G.incidence),default=0);self.modulus=max(2,max_degree+1)if modulus is None else modulus
        if type(self.modulus)is not int or self.modulus<=max_degree or self.modulus<2:raise ValueError('actual exact source profile count modulus')
        try:
            for t,R in enumerate(C.history):
                D={};K=defaultdict(list);P={}
                for v,c in enumerate(R):
                    self.W.charge(1,kind='actual source color representative')
                    if c not in D:self.A.add(2);D[c]=v
                if t:
                    for c,v in D.items():p=C.history[t-1][v];K[p].append(c);P[c]=p
                    self.A.add(3*len(D)+len(K));self.parent.append(P);self.children.append(dict(K))
                else:self.parent.append({});self.children.append({})
                self.reps.append(D)
            self.final=self.reps[-1]
        except BaseException:self.close();raise
    def close(self):
        self.profiles.clear();self.predicates.clear();self.features.clear();self.reps.clear();self.children.clear();self.parent.clear();self.A.close();self.B=None
    def reset(self):
        self.B=self.Builder(self.G.schema,self.modulus,L=self.L);self.predicates.clear();self.features.clear();self.stats=Counter();return self.B
    def profile(self,t,c):
        if not 1<=t<=self.C.rounds or c not in self.reps[t]:raise ValueError('actual source profile class')
        k=t,c;Q=self.profiles.get(k)
        if Q is None:
            Q=self.G.profile(self.reps[t][c],self.C.history[t-1]);self.A.add(1+sum(3+len(a[2])+len(a[3])for a in Q));self.profiles[k]=Q
        return Q
    def ns(self,t,c):return self.G.node_types[self.reps[t][c]]
    def value(self,f,c):
        v=self.final[c];t=f.round
        if not t:return int(self.G.node_types[v]==f.coordinate[0])
        return self.profile(t,self.C.history[t][v])[f.coordinate]
    def feature(self,f):
        """Actual physical expression for this exact typed count.
        Aliased equal ports are one predicate factor (idempotence).
        Source values exact in chosen modulus; future modular law explicit.
        """
        if f in self.features:return self.features[f]
        B=self.B;t=f.round
        if not t:r=B.namespace(f.coordinate[0])
        else:
            route,j,alias,P=f.coordinate;D={};X=[]
            for port,(a,c)in enumerate(zip(alias,P)):
                if a in D:
                    if D[a]!=c:raise AssertionError('actual source alias same earlier color')
                    continue
                D[a]=c;X.append((port,self.predicate(t-1,c)))
            r=B.contract(route,j,tuple(X),alias=alias)
        self.features[f]=r;self.stats['feature_operations']+=1;return r
    def predicate(self,t,c):
        """Exact-on-source predicate for one actual earlier color.
        Parent purity enforced, then selected real count equalities
        distinguish its remaining source siblings. Unknown source
        signatures are not required to follow any stored color IDs.
        """
        k=t,c
        if k in self.predicates:return self.predicates[k]
        B=self.B
        if not t:r=self.feature(Feature(0,(self.ns(t,c),)))
        else:
            p=self.parent[t][c];Q=self.profile(t,c);alive=set(self.children[t][p]);alive.remove(c);R=[self.predicate(t-1,p)]
            while alive:
                O={}
                for d in alive:
                    X=self.profile(t,d)
                    for q in set(Q)|set(X):
                        if Q[q]!=X[q]:O.setdefault(q,set()).add(d)
                if not O:raise AssertionError('actual distinct refined siblings lack distinguishing coordinate')
                # Priority maximizes actual covered competitors; prefer
                # already compiled expressions, then fewer missing
                # actual shared predecessor definitions. Not a code-bound.
                q=max(O,key=lambda q:(len(O[q]),int(Feature(t,q)in self.features),-sum((t-1,z)not in self.predicates for z in set(q[3])),-len(q[3]),repr(q)))
                f=Feature(t,q);R.append(B.equal(self.feature(f),Q[q]));alive.difference_update(O[q]);self.stats['predicate_tests']+=1
            r=R[0]if len(R)==1 else B.product(tuple(R))
        self.predicates[k]=r;return r
    def witnesses(self,a,b):
        """All first actual typed distinguishing count operations for
        a conflict pair; no arbitrary scalar feature family enumeration.
        """
        x=self.final[a];y=self.final[b];t=next(i for i,R in enumerate(self.C.history)if R[x]!=R[y])
        if not t:return tuple(Feature(0,(n,))for n in sorted({self.G.node_types[x],self.G.node_types[y]}))
        A=self.profile(t,self.C.history[t][x]);B=self.profile(t,self.C.history[t][y])
        return tuple(Feature(t,q)for q in sorted(set(A)|set(B))if A[q]!=B[q])
    def demands(self,P,desired):
        """Desired source map (physical group,encoded analysis color)
        -> proposed finite class. One shared contextual program per
        offered group set. Equal stable color with conflicting desired
        class is impossible for any local equivariant op in this schema.
        """
        D=dict(desired);M=defaultdict(dict)
        if not set(D)<=set(P.post):raise ValueError('actual complete contextual count cell map')
        for g,w in P.post:
            c=color_id(w);y=D.get((g,w),0)
            if c not in self.final or type(y)is not int or y<0:raise ValueError('actual source contrast color/label')
            M[g][c]=y
        return dict(M)
    def shared(self,groups):
        D={}
        for H in groups:
            for c,y in H.items():
                if c in D and D[c]!=y:return None
                D[c]=y
        return D
    @staticmethod
    def conflicts(D,values):
        C=defaultdict(set)
        for c,y in D.items():C[values[c]].add(y)
        return sum(len(Y)>1 for Y in C.values())
    def separation(self,D,*,weights=None):
        """Greedy operation feature discovery across all actual desired
        color conflicts. At each unresolved block take one actual
        conflicting pair and its first typed profile witnesses, score
        their exact differentiation of ALL current conflicting blocks.
        Strict finite refinement; no predetermined horizon or degree.
        """
        Y=dict(D)
        if not Y or not set(Y)<=set(self.final)or any(type(y)is not int or y<0 for y in Y.values()):raise ValueError('actual nonempty requested source color partition')
        W={c:F(1)for c in Y}if weights is None else {c:F(weights.get(c,0))for c in Y}
        if any(v<0 for v in W.values()):raise ValueError('actual nonnegative source use priority')
        K={c:()for c in Y};F0=[];seen=set()
        def conflict_weight(A):
            Z=defaultdict(lambda:defaultdict(F))
            for c,v in A.items():Z[v][Y[c]]+=W[c]
            return sum((sum(T.values())**2-sum(v*v for v in T.values()))/2 for T in Z.values())
        while True:
            B=defaultdict(list)
            for c,v in K.items():B[v].append(c)
            O=set()
            for T in B.values():
                a=T[0];b=next((v for v in T if Y[v]!=Y[a]),None)
                if b is not None:O.update(self.witnesses(a,b))
            O-=seen
            if not O:
                if self.conflicts(Y,K):raise AssertionError('actual distinct source colors remain but no available witness')
                break
            before=conflict_weight(K);best=None;U=None
            for f in sorted(O,key=lambda f:(f.round,f.coordinate)):
                self.W.charge(len(Y),kind='actual all-use contextual feature separation proposal');Z={c:K[c]+(self.value(f,c),)for c in Y};g=before-conflict_weight(Z);d=len(set(Z.values()))-len(B)
                # All weights may be zero; exact number of refined
                # blocks is a secondary finite progress criterion.
                if d and (best is None or(g,d,-f.round)>best):best=g,d,-f.round;U=f,Z
            if U is None:raise AssertionError('actual witness must refine current source partition')
            f,K=U;seen.add(f);F0.append(f);self.stats['separating_features']+=1
            yield tuple(F0),K
            if not self.conflicts(Y,K):break
    def _tree(self,F0,K,Y,depth,ids,digit):
        B=self.B;V={Y[c]//(self.modulus**digit)%self.modulus for c in ids}
        if len(V)==1:return B.constant(next(iter(V)))
        if depth>=len(F0):raise AssertionError('actual separation table not pure')
        G=defaultdict(list)
        for c in ids:G[K[c][depth]].append(c)
        if len(G)==1:return self._tree(F0,K,Y,depth+1,ids,digit)
        f=self.feature(F0[depth]);Q={v:self._tree(F0,K,Y,depth+1,I,digit)for v,I in G.items()}
        # A source-unobserved branch is an explicit operation default.
        # Choose a most reused actual child expression; no learned raw
        # value lookup or hidden answer. Exact source all branch laws.
        D=Counter(Q.values());a=max(D,key=lambda r:(D[r],-r));R=[(a,1)]
        for v,r in sorted(Q.items()):
            if r==a:continue
            z=B.affine(((r,1),(a,-1)));R.append((B.product((B.equal(f,v),z)),1))
        return a if len(R)==1 else B.affine(tuple(R))
    def compile(self,D,F0,K):
        Y=dict(D)
        if self.B is None:self.reset()
        p=self.modulus;m=max(Y.values(),default=0);r=1
        while m>=p**r:r+=1
        R=tuple(self._tree(F0,K,Y,0,tuple(sorted(Y)),j)for j in range(r));M=self.B.finish(R)
        return Offer(M,MappingProxyType(Y),tuple(F0),dict(self.stats,outputs=r,wire_bytes=len(M.wire())))
    def exact(self,D,*,weights=None):
        """Construct one actual portable expression program realizing
        the arbitrary requested partition on observed source support.
        Only a finite greedy proposal; actual physical price/replay.
        """
        self.reset();Y=dict(D);K={c:()for c in Y};F0=()
        for F0,K in self.separation(Y,weights=weights):pass
        return self.compile(Y,F0,K)
    def many(self,desired_by_group,partition=None,*,weights=None):
        """One physical contextual expression DAG, arbitrary groups and
        shared operation blocks. Compatible groups may use one output
        function (same desired label on overlap); incompatible groups
        must split. Common base-modulus digit width preserves equality
        of conceptual classes across every actual group. `partition`
        is actual offered block grouping, no all-sharing optimum claim.
        """
        D={g:dict(Y)for g,Y in desired_by_group.items()}
        if not D or any(not Y for Y in D.values()):raise ValueError('actual nonempty group source desired maps')
        if partition is None:
            # Coarsest all-shared if compatible; otherwise actual
            # deterministic compatible group-cohort proposal.
            blocks=[]
            for g in sorted(D):
                for T in blocks:
                    if self.shared(D[h]for h in (*T,g))is not None:T.append(g);break
                else:blocks.append([g])
        else:blocks=tuple(tuple(T)for T in partition)
        if set(g for T in blocks for g in T)!=set(D)or sum(map(len,blocks))!=len(D)or any(not T for T in blocks):raise ValueError('actual complete distinct shared group partition')
        B=self.reset();m=max(y for Y in D.values()for y in Y.values());p=self.modulus;r=1
        while m>=p**r:r+=1
        O=[];I={};G={};F=[]
        for T in blocks:
            Y=self.shared(D[g]for g in T)
            if Y is None:raise Refused('incompatible actual color classes cannot share one contextual local operation')
            K={c:()for c in Y};F0=()
            for F0,K in self.separation(Y,weights=weights):pass
            V=tuple(self._tree(F0,K,Y,0,tuple(sorted(Y)),j)for j in range(r));X=[]
            for q in V:
                if q not in I:I[q]=len(O);O.append(q)
                X.append(I[q])
            for g in T:G[g]=tuple(X)
            F.extend(F0)
        M=B.finish(tuple(O));H=tuple(sorted(G.items()));return BankOffer(M,H,MappingProxyType({g:MappingProxyType(Y)for g,Y in D.items()}),tuple(F),dict(self.stats,groups=len(D),shared_blocks=len(blocks),outputs=len(O),key_digits=r,wire_bytes=len(M.wire())))
    def candidate_features(self,D,*,weights=None):
        """Real derived feature operations along source separation
        path. Even an expensive exact desired partition can yield a
        cheap NEW actual partition via a contextual count/predicate.
        No source label fitting of unseen values. Caller fits exact
        all-use query+answer head and actual full physical fee.
        """
        self.reset();seen=set()
        for F0,K in self.separation(D,weights=weights):
            f=F0[-1];r=self.feature(f);M=self.B.finish((r,));w=M.wire()
            if w not in seen:seen.add(w);yield Offer(M,MappingProxyType({c:self.value(f,c)for c in self.final}),(f,),dict(self.stats,wire_bytes=len(w)))
            # Binary gates from actual witness values only. A profile
            # coordinate may yield many actual classes; one exact
            # equality gives lower physical key alphabet cost.
            for v in sorted({self.value(f,c)for c in D}):
                q=self.B.equal(r,v);M=self.B.finish((q,));w=M.wire()
                if w not in seen:seen.add(w);yield Offer(M,MappingProxyType({c:int(self.value(f,c)==v)for c in self.final}),(f,),dict(self.stats,wire_bytes=len(w)))


@dataclass(frozen=True)
class Gauge:
    labels:object  # analysis cell -> conceptual class ID (nondefault)
    key_map:object # conceptual ID -> actual portable output bytes
    distinct:int


def physical_gauge(P,programs,*,outputs=None):
    """Bind actual decoded contextual operation(s) to the same complete
    source graph and analysis classes. No inference from matching label
    names or source color IDs. Equal analysis colors must emit the same
    actual key for that group; otherwise this chart is invalid for the
    offered operation (e.g. a raw lexical atom or richer nonlocal read).

    `programs` mapping actual group -> Program; same object reused once.
    Optional group-specific output index tuples for shared DAG programs.
    """
    if not P.sealed:raise ValueError('actual complete contextual donor chart')
    G=P.graph;C=P.color;C.check(G);O=dict(programs);I={}if outputs is None else dict(outputs)
    if set(O)!=set(P.P.groups):raise ValueError('actual complete contextual operation group binding')
    N=defaultdict(set)
    for g,w in P.post:N[g].add(color_id(w))
    A=Arena(G.L);R={};Z=defaultdict(list)
    try:
        # Physical equal Program definitions share ONE evaluation.
        for g,M in O.items():
            if not M.matches(G):raise ValueError('actual same contextual operation source graph')
            Z[M.wire()].append(g)
        for K,groups in Z.items():
            M=O[groups[0]]
            # Every actual node whose color is used by any selected
            # group is required; no representative-only hidden scope.
            need=set().union(*(N[g]for g in groups));D=tuple(i for i,c in enumerate(C.colors)if c in need);A.add(len(D))
            with M.evaluate(G,D)as V:
                for g in groups:
                    J={};o=I.get(g)
                    for v in D:
                        c=C.colors[v]
                        if c not in N[g]:continue
                        G.W.charge(1,kind='actual complete decoded context key gauge');w=V.key(v,o)
                        if c in J and J[c]!=w:raise Refused('actual contextual operation refines declared source color: rebuild richer graph chart')
                        if c not in J:A.add(2+len(w));J[c]=w
                    if set(J)!=N[g]:raise AssertionError('actual complete used contextual key colors')
                    for c,w in J.items():R[g,u(c)]=w
            A.drop(len(D))
        K=tuple(sorted(set(R.values())));J={w:i for i,w in enumerate(K)}
        return Gauge(MappingProxyType({c:J[w]for c,w in R.items()if J[w]}),MappingProxyType({j:w for j,w in enumerate(K)}),len(K))
    finally:A.close()


def score_direct(P,rate,*,state=None):
    """Exact strongest matched query CONTROL laws at same rate, no
    class/head fitting. `independent` ignores common key but retains
    all actual raw private witness variables. `detached` uses product
    of the full joint common-key marginals, preserving per-role laws.
    Actual serialized control CP fee required separately.
    """
    from context_key_graph import detached_ratios
    from predictive_state_operations import ticks
    from causal_join_emitter import mul,add
    a=F(rate);S=P.S;L=P.L
    if not P.sealed or not 0<a<1:raise ValueError('actual complete proper matched control')
    def cost(R):
        x=y=0
        for f,(l,h)in zip(P.frames,R):
            x+=f.count*ticks(1-a+a*l,P.bits)[0];y+=f.count*ticks(1-a+a*h,P.bits)[1]
        return x,y
    def ratios():
        for f in P.frames:
            U=[]
            for D in f.roles:
                V=[0]*f.k
                for z in D.values():
                    for j,v in enumerate(z):V[j]=add(V[j],v,L)
                U.append(V)
            T=[]
            for j in range(f.k):
                n=1
                for V in U:n=mul(n,V[j],L)
                T.append(n)
            h=0
            for n in T[1:]:h=add(h,n,L)
            yield P.ratio(f,T[0],h,fallback='original')
    R={'independent':cost(ratios())}
    if state is not None:
        if state.P is not P or state.fallback!='original':raise ValueError('actual same original-empty contextual source state')
        R['detached']=cost(detached_ratios(state))
    return R


@dataclass(frozen=True)
class FitResult:
    gauge:object
    all_rate_upper:int
    offers:tuple
    verified:object
    controls:dict
    stats:dict
    reason:object=None


def fit(P,programs,answers,Y,By,initial_rate,*,base_bytes,build,fee_floor,required=0,physical=None,verify=None,outputs=None,seconds=None,gradient_factory=None):
    """Actual contextual portable law callback `build(point)->complete
    CP` (already bound to decoded same programs/provider and original-old
    empty fallback). Exact source count/perspective fit on actual realized
    program output gauge; optional independent native exact gradient.
    No root raw replay until an actual high-value full-code candidate.
    `fee_floor` is certified actual whole-code lower in score ticks.
    """
    from contextlib import ExitStack
    from latent_join_keys import State
    from joint_key_head import Panel,from_state,REFUSALS
    from joint_key_em import em_upper,sparse_offers
    from weak_answer_witness import Replay,checked_interval
    G=physical_gauge(P,programs,outputs=outputs);S=State(P,initial_rate,G.labels.items(),fallback='original');Q=None
    try:
        Q=Panel(from_state(S,None,answers,Y,By,key_map=G.key_map),answers,P.bits,P.L,P.W,P.source_token,P.old_token,expected_frames=len(P.frames))
        with ExitStack()as stack:
            grad=None
            if gradient_factory is not None:
                N=gradient_factory(Q)
                if hasattr(N,'__enter__')and hasattr(N,'__exit__'):N=stack.enter_context(N)
                elif hasattr(N,'close'):stack.callback(N.close)
                grad=getattr(N,'gradient',N)
            E=em_upper(Q,initial_rate,fee_floor=fee_floor,required=required,seconds=seconds,gradient=grad);U=E.gradient.upper-fee_floor
            if U<=required:return FitResult(G,U,(),None,{},E.stats)
            out=[];reason=None
            try:
                for q in dict.fromkeys((Q.point(F(initial_rate)),*E.offers)):
                    Z,s=sparse_offers(Q,q,build,base_bytes,fee_floor=fee_floor,physical=physical,seconds=seconds);out.extend(Z)
            except REFUSALS as e:reason=str(e)
            out=tuple(sorted(out,key=lambda r:(-r.paid[0],len(r.cp),r.cp)));J=None;controls={}
            if out:
                T=out[0]
                try:controls=score_direct(P,T.point.rate,state=S)
                except REFUSALS as e:reason=str(e)
                # Same-input old-answer control: exact no-head query
                # CP and raw query score, no added semantic answer law.
                try:
                    cp=build(Q.point(T.point.rate));fee=8*(len(cp)-base_bytes)*P.S
                    controls['same_input']=dict(cp=cp,paid=(T.score['query'][0]-fee,T.score['query'][1]-fee))
                except REFUSALS as e:reason=str(e)
                if verify is not None and T.paid[0]>required:
                    try:
                        R=verify(T.cp)
                        if not isinstance(R,Replay)or not R.complete or R.cp!=T.cp or R.source_token!=P.source_token or R.old_token!=P.old_token or R.bits!=P.bits or R.frames!=Q.N:raise Refused('actual independent decoded contextual full source replay')
                        a,b=checked_interval(R.raw);c,d=T.score['joint'];fee=8*(len(T.cp)-base_bytes)*P.S
                        if max(a,c)>min(b,d):raise ValueError('actual contextual count vs decoded replay mismatch')
                        if a-fee>required:J=dict(cp=T.cp,point=T.point,paid=(max(a,c)-fee,min(b,d)-fee),raw=(max(a,c),min(b,d)))
                    except REFUSALS as e:reason=str(e)
            return FitResult(G,U,out,J,controls,E.stats,reason)
    finally:
        if Q is not None:Q.close()
        S.close()
