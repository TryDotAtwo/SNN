"""General source-derived event reification and learned binding offers.

Any actual finite typed provider post tuple can be represented as one
fresh private occurrence entity with ordered role edges. Fresh-only
reification is exactly the original weighted raw tuple relation for
the declared COUNT projection reads (one complete occurrence per
entity). DISTINCT projected witness support is not the same measure
if original entity identity is projected out.
Changing the operation to reuse/merge selected entity witnesses is a
NEW learned binding law: roles can now be multivalued, so do not claim
old tuple correlations preserved. Same selected emitted word witness
can update its entity through later actual observed role ports.

No supplied ontology, words, fixed arity, target labels or source IDs
in CP. Actual typed role interfaces and source witness equality
alignments supplied by owner. Arbitrary PGM selectors/templates remain
general exact fallback, including derived joins and closure.
"""
from dataclasses import dataclass
from collections import defaultdict
from itertools import product
from nominal_binding_kernel import Ref,Selector,Kernel,Launch
from nominal_binding_language import Effect,Emitter,Route,Post,Command,Model
from persistent_graph_program import Program,Template,Step
from persistent_incidence_memory import Spec
from rooted_pattern_contract import Pattern,Edge
from latent_stack_language import Tickets
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from causal_native_package import index

@dataclass(frozen=True)
class Schema:
    pre:tuple # actual provider pre routes -> typed public ports
    post:tuple # actual completed provider post routes -> typed public ports
    words:tuple # actual output anchor role per active post; None = neutral no-effect route
    groups:tuple # actual offered shared entity type class per post route
    def __post_init__(self):
        if type(self.pre)is not tuple or type(self.post)is not tuple or not self.pre or not self.post or len(self.words)!=len(self.post)or len(self.groups)!=len(self.post)or any(type(A)is not tuple or any(type(t)is not int or t<0 for t in A)for A in self.pre+self.post)or any(type(g)is not int or g<0 for g in self.groups):raise ValueError("actual finite typed observed role schema")
        for w,A in zip(self.words,self.post):
            if w is None:continue
            J=(w,)if type(w)is int else w
            if type(J)is not tuple or not J:raise ValueError("actual nonempty ordered output role list or neutral None")
            for j in J:index(j,len(A))
    def output(self,j):
        w=self.words[index(j,len(self.words))]
        return None if w is None else(w,)if type(w)is int else w
    @property
    def anchors(self):return tuple(sorted(set(t for A in self.pre+self.post for t in A)))
    @property
    def entities(self):
        D={};base=max(self.anchors,default=-1)+1
        return tuple(D.setdefault(g,base+len(D))for g in self.groups)

@dataclass(frozen=True)
class ReadPlan:
    pre:int
    source:int
    matches:tuple # (actual pre arg pos, actual stored source role pos)
    bind_posts:tuple=() # current post routes use same selected entity effect
    multiplicity:bool=True
    render:object=None # actual paid outer render op, e.g. typed donor→stopped span
    def __post_init__(self):
        if self.render is not None and(type(self.render)is not int or self.render<0):raise ValueError("actual outer renderer operation ID")
        if type(self.matches)is not tuple or tuple(sorted(set(self.matches)))!=self.matches or type(self.bind_posts)is not tuple or tuple(sorted(set(self.bind_posts)))!=self.bind_posts or type(self.multiplicity)is not bool:raise ValueError("actual anonymous typed source read plan")
    def check(self,S):
        A=S.pre[index(self.pre,len(S.pre))];B=S.post[index(self.source,len(S.post))]
        if S.words[self.source] is None:raise ValueError("actual active prior output anchor route")
        for i,j in self.matches:
            if A[index(i,len(A))]!=B[index(j,len(B))]:raise ValueError("actual same typed source equality witness")
        for j in self.bind_posts:
            if S.entities[index(j,len(S.post))]!=S.entities[self.source]or S.words[j] is None:raise ValueError("actual same private entity type for retained effect")
        return self

@dataclass(frozen=True)
class ReusePlan:
    post:int
    source:int
    matches:tuple # (actual current post arg pos, stored prior role pos)
    multiplicity:bool=True
    def __post_init__(self):
        if type(self.matches)is not tuple or tuple(sorted(set(self.matches)))!=self.matches or type(self.multiplicity)is not bool:raise ValueError("actual anonymous typed reuse rule")
    def check(self,S):
        A=S.post[index(self.post,len(S.post))];B=S.post[index(self.source,len(S.post))]
        if S.words[self.post] is None or S.words[self.source] is None or S.entities[self.post]!=S.entities[self.source]:raise ValueError("actual compatible private entity reuse type")
        for i,j in self.matches:
            if A[index(i,len(A))]!=B[index(j,len(B))]:raise ValueError("actual same typed binding equality witness")
        return self

def point(j=1):return Tickets(((j,1),))

class Builder:
    """Actual ordinary reusable PGM/NBI1 CP, no new parser. Direct
    and private reification controls share the exact provider schema.
    All physical payloads paid; no model quality prediction.
    """
    def __init__(self,S,*,direct=False):
        if not isinstance(S,Schema)or type(direct)is not bool:raise ValueError("actual reification schema")
        self.S=S;self.direct=direct;self.R=[];self.P=[];self.T=[];self.K=[];self.L=[];self.E=[];self.posts=[];self.routes=[Route(A,(),point(0))for A in S.pre];self.roles=[];self.markers=[];self.fresh=[];self.reuse=[];self.fresh_launch=[]
        for j,A in enumerate(S.post):
            n=len(A);e=S.entities[j]
            if S.words[j] is None:
                # Current no-output-provider role known only after
                # observed event. No private allocation/write. Pre
                # head remains causal and may still predict other
                # spans; actual old reserve handles this observation.
                self.markers.append(None);self.roles.append(());self.fresh.append(None);self.reuse.append(None);self.fresh_launch.append(None);self.posts.append(Post(A,()));continue
            if direct:
                r=self.edge(A);self.markers.append(r);self.roles.append(())
                t=self.template(Template(A,(Step(1,(r,tuple(range(n)),1)),)))
                k=self.kernel(Kernel(A,(t,),(),point()));self.fresh.append(k);self.reuse.append(None)
            else:
                r=self.edge((e,));R=tuple(self.edge((e,a))for a in A);self.markers.append(r);self.roles.append(R)
                steps=(Step(1,(r,(n,),1)),)+tuple(Step(1,(r,(n,i),1))for i,r in enumerate(R))
                t=self.template(Template(A,(Step(0,(e,)),)+steps))
                k=self.kernel(Kernel(A,(t,),(),point()));self.fresh.append(k)
                t=self.template(Template(A+(e,),steps));self.reuse.append(self.kernel(Kernel(A+(e,),(t,),(),point())))
            z=self.launch(Launch(Selector(None,(),tuple(Ref(0,i)for i in range(n))),k));self.fresh_launch.append(z)
            self.posts.append(Post(A,(Command(tuple(range(n)),(z,),point()),)))
    def edge(self,T):i=len(self.R);self.R.append(tuple(T));return i
    def pattern(self,Q):
        # Pure semantic identical observer sharing, not parameter row
        # alias by current values.
        try:return self.P.index(Q)
        except ValueError:i=len(self.P);self.P.append(Q);return i
    def template(self,T):
        try:return self.T.index(T)
        except ValueError:i=len(self.T);self.T.append(T);return i
    def kernel(self,K):
        # Distinct physical operation parameters remain distinct.
        i=len(self.K);self.K.append(K);return i
    def launch(self,J):i=len(self.L);self.L.append(J);return i
    def _pattern(self,source,external,matches,words=None):
        """Fresh reification marker+requested typed roles, actual
        anonymous equality variables. No assumed disequality across
        distinct vars, same variable true alias. Unmentioned roles
        omitted; no artificial multiplicity."""
        S=self.S;B=S.post[source]
        demand=tuple(sorted({j for i,j in matches}|(set(words)if words is not None else set())))
        if self.direct:
            T=tuple(B[j]for j in demand);D={j:i for i,j in enumerate(demand)}
            E=(Edge(self.markers[source],tuple((j,D[j])for j in demand),None),)
            roots=()if words is None else tuple(D[j]for j in words)
        else:
            T=(S.entities[source],)+tuple(B[j]for j in demand);D={j:i+1 for i,j in enumerate(demand)}
            E=(Edge(self.markers[source],((0,0),),None),)+tuple(Edge(self.roles[source][j],((0,0),(1,D[j])),None)for j in demand)
            roots=(0,)if words is None else(0,)+tuple(D[j]for j in words)
        B0=tuple(sorted(set((D[j],i)for i,j in matches)))
        Q=Pattern(T,E,roots);return self.pattern(Q),B0,roots
    def reuse_plan(self,p,*,row=None):
        """Use a prior entity selected by actual typed equality
        constraints, else proper fresh allocation. Optional actual
        shared row chooses fresh vs reuse alternative on all uses.
        """
        if self.direct:raise ValueError("direct lexical tuple control has no private entity")
        p.check(self.S);A=self.S.post[p.post];k=self.reuse[p.post]
        q,B,V=self._pattern(p.source,A,p.matches);sel=Selector(q,B,tuple(Ref(0,i)for i in range(len(A)))+(Ref(1,V[0]),),p.multiplicity)
        z=self.launch(Launch(sel,k,0,self.fresh[p.post]))
        if row is None:P=(z,);r=point()
        else:P=(self.fresh_launch[p.post],z);r=row;r.check(3)
        self.posts[p.post]=Post(A,(Command(tuple(range(len(A))),P,r),))
        return z
    def merge_plan(self,post,selector,entity_count,*,row=None):
        """General source-proposed multi-entity unification. Actual
        selector outputs all current post anchors then entity_count
        typed private handles, can come from arbitrary conjunctive
        relations, repeated aliases allowed. Merge transports every
        retained old relation before attaching current role values.
        """
        if self.direct or type(entity_count)is not int or entity_count<2:raise ValueError("actual private multi-entity merge")
        A=self.S.post[index(post,len(self.S.post))];e=self.S.entities[post];n=len(A);T=A+(e,)*entity_count
        if self.S.words[post] is None:raise ValueError("actual active post entity target")
        steps=(Step(2,tuple(range(n,n+entity_count))),Step(1,(self.markers[post],(n,),1)))+tuple(Step(1,(r,(n,i),1))for i,r in enumerate(self.roles[post]))
        t=self.template(Template(T,steps));k=self.kernel(Kernel(T,(t,),(),point()));z=self.launch(Launch(selector,k,0,self.fresh[post]))
        if row is None:P=(z,);r=point()
        else:P=(self.fresh_launch[post],z);r=row;r.check(3)
        self.posts[post]=Post(A,(Command(tuple(range(n)),P,r),))
        return z
    def read_plan(self,p):
        p.check(self.S);A=self.S.pre[p.pre];B=self.S.post[p.source];U=self.S.output(p.source)
        q,R,J=self._pattern(p.source,A,p.matches,U);effects=[]
        if self.direct:
            if p.bind_posts:raise ValueError("direct tuple control has no retained entity effect")
            T=tuple(B[w]for w in U);word=tuple(range(len(U)))
        else:
            T=(self.S.entities[p.source],)+tuple(B[w]for w in U);word=tuple(range(1,len(U)+1))
            for j in p.bind_posts:
                X=self.S.post[j];refs=tuple(Ref(1,i)for i in range(len(X)))+(Ref(0,0),)
                effects.append((j,Effect(self.reuse[j],refs,True)))
        s=Selector(q,R,tuple(Ref(1,v)for v in J),p.multiplicity)
        i=len(self.E);self.E.append(Emitter(A,T,s,word,p.render,tuple(effects)))
        old=self.routes[p.pre];self.routes[p.pre]=Route(A,old.emitters+(i,),old.row)
        return i
    def head(self,pre,row):
        r=self.routes[index(pre,len(self.routes))];self.routes[pre]=Route(r.types,r.emitters,row)
    def finish(self):
        P=Program(Spec(tuple(self.R)),tuple(self.P),(),tuple(self.T))
        return Model(P,self.S.anchors,tuple(self.K),tuple(self.L),tuple(self.E),tuple(self.routes),tuple(self.posts))

@dataclass(frozen=True)
class Occurrence:
    """Actual prior/post owner event interface, no answer semantic label.
    `word` is opaque actual public anchor identity of completed span,
    `pre_values` are already known before that span. Post roles only
    become observations on actual completed event."""
    pre:int
    pre_values:tuple
    post:int
    values:tuple
    word:object # actual output anchor key or None on neutral post
    reset:bool

def occurrence_key(S,e):
    U=S.output(e.post)
    if U is None:return None
    V=tuple(e.values[j]for j in U);w=(e.word,)if type(e.word)is bytes else e.word
    if type(w)is not tuple or w!=V or any(type(x)is not bytes for x in w):raise ValueError("actual complete ordered output anchor identity tuple")
    return tuple((S.post[e.post][j],v)for j,v in zip(U,V))

def role_witnesses(S,events,L,records,*,owner_certified=False):
    """Input/next-event inverse *proposal*, not likelihood score.
    Enumerate actual preceding occurrences with same observed opaque
    word identity (a possible prior lexical emission). Typed role
    agreement pairs are exact equality from real pre-event values
    and old stored role tuple. Return complete witnessed relations,
    not all arbitrary position subsets or hidden gold aliases.
    Reset applies only AFTER target completion. No future memory.
    Source provider identity/word stability owner certified.
    """
    if owner_certified is not True or type(records)is not int or records<1:raise ValueError("actual complete causal provider source receipt")
    H=Arena(L);W=defaultdict(list);O={};n=0;hits=0;reason=None;complete=True
    try:
        for e in events:
            if not isinstance(e,Occurrence)or len(e.pre_values)!=len(S.pre[index(e.pre,len(S.pre))])or len(e.values)!=len(S.post[index(e.post,len(S.post))])or type(e.reset)is not bool:raise ValueError("actual source event/role/word extent")
            A=S.pre[e.pre];B=S.post[e.post];L.charge(1+len(A)+len(B));n+=1
            if any(type(v)is not bytes for v in e.values):raise ValueError("actual observed public anchor keys")
            key=occurrence_key(S,e)
            if key is None:
                if e.reset:
                    H.drop(sum(3+len(V)+sum(len(v)for v in V)for A0 in W.values()for j,V in A0));W.clear()
                continue
            old=W.get(key,())
            for j,V in old:
                T=S.post[j];L.charge(1+len(A)*len(T));P=tuple((i,k)for i,a in enumerate(A)for k,b in enumerate(T)if a==b and e.pre_values[i]is not None and e.pre_values[i]==V[k])
                # Every witnessed equality visible, including multiple
                # same-sort roles. Do NOT force all equal values to
                # unify or claim this is a semantic entity label.
                q=e.pre,j,P
                if q not in O:
                    if len(O)>=records:raise Refused("actual nominal source role witness records")
                    H.add(3+2*len(P));O[q]=0
                O[q]+=1;hits+=1
            if e.reset:
                H.drop(sum(3+len(V)+sum(len(v)for v in V)for A0 in W.values()for j,V in A0));W.clear()
            else:
                H.add(3+len(e.values)+sum(len(v)for v in e.values));W[key].append((e.post,e.values))
        return dict(events=n,witnesses=hits,offers=tuple((ReadPlan(i,j,p),w)for (i,j,p),w in sorted(O.items(),key=lambda z:(-z[1],z[0]))),complete=complete,reason=reason,
                    scope="all actual same-typed opaque-word-key causal alignment records, not all render equivalences, proposal only")
    except Refused as e:
        reason=str(e);complete=False
        return dict(events=n,witnesses=hits,offers=tuple((ReadPlan(i,j,p),w)for (i,j,p),w in sorted(O.items(),key=lambda z:(-z[1],z[0]))),complete=False,reason=reason,
                    scope="partial actual source role witness alignment, unresolved remainder")
    finally:H.close()

def reuse_witnesses(S,events,L,records,*,owner_certified=False,allow_prior_output=False):
    """Actual input-only causal role-binding proposals, unlike direct
    lexical copy: match PRIOR event records by shared typed NON-word
    role anchors, then expose complete role alignment and cross-word
    reuse incidence. Actual same entity sort is an offered type
    hypothesis, not inferred gold ontology. Postings enumerate every
    such prior occurrence; no arbitrary role subset masks.

    A positive cross-word witness exhibits real new binding structure
    opportunity, not likelihood gain. Actual linked proper head and
    repeat-all-use transition replay must decide physical value.
    """
    if owner_certified is not True or type(records)is not int or records<1 or type(allow_prior_output)is not bool:raise ValueError("actual complete causal provider source receipt")
    H=Arena(L);A=[];Q=defaultdict(list);O={};n=0;pairs=0;cross=0;held=0
    try:
        for e in events:
            if not isinstance(e,Occurrence)or len(e.values)!=len(S.post[index(e.post,len(S.post))])or any(type(v)is not bytes for v in e.values)or type(e.reset)is not bool:raise ValueError("actual completed public role observation")
            T=S.post[e.post];w=S.output(e.post);key=occurrence_key(S,e)
            if w is None:
                n+=1
                if e.reset:H.drop(held);held=0;Q.clear();A.clear()
                continue
            R=tuple((t,v)for i,(t,v)in enumerate(zip(T,e.values))if i not in w);J=set();B=Arena(L)
            try:
                for k in set(R):
                    L.charge(1+len(Q.get(k,())))
                    for j in Q.get(k,()):
                        if j not in J:B.add(1);J.add(j)
                for j in sorted(J):
                    old=A[j];U=S.post[old.post];v=S.output(old.post)
                    if S.entities[e.post]!=S.entities[old.post]:continue
                    L.charge(1+len(T)*len(U));P=tuple((i,k)for i,t in enumerate(T)for k,s in enumerate(U)if i not in w and (allow_prior_output or k not in v)and t==s and e.values[i]==old.values[k])
                    if not P:raise ArithmeticError("actual shared nonword posting witness")
                    q=e.post,old.post,P;r=O.get(q)
                    if r is None:
                        if len(O)>=records:raise Refused("actual nominal reuse proposal records")
                        H.add(5+2*len(P));r=[0,0];O[q]=r
                    different=key!=occurrence_key(S,old);r[0]+=1;r[1]+=int(different);pairs+=1;cross+=int(different)
            finally:B.close()
            n+=1
            if e.reset:
                H.drop(held);held=0;Q.clear();A.clear()
            else:
                U=tuple(zip(T,e.values))if allow_prior_output else R
                z=3+len(e.values)+sum(len(v)for v in e.values)+len(set(U));H.add(z);held+=z;i=len(A);A.append(e)
                for k in set(U):Q[k].append(i)
        reason=None;complete=True
    except Refused as ex:reason=str(ex);complete=False
    finally:H.close()
    return dict(events=n,pairs=pairs,cross_word_pairs=cross,offers=tuple((ReusePlan(i,j,p),x,y)for (i,j,p),(x,y)in sorted(O.items(),key=lambda z:(-z[1][1],-z[1][0],z[0]))),complete=complete,reason=reason,
                allow_prior_output=allow_prior_output,scope="actual current nonword role aligned to prior declared roles, offered entity types; raw cross-word incidence, not semantic gold or likelihood")

def build_transitions(S,reads,heads,*,direct=False,reuses=()):
    """Actual owner-schema transition component without hardcoded
    unary/arity/role labels. Reads are ordered physical ReadPlans,
    heads=(actual pre route,proper Tickets local outcomes) in that
    order. Reuses=(actual ReusePlan,optional proper fresh/reuse row)
    replace the default fresh post operation. Neutral no-output
    posts are explicit words=None and never allocate entities.

    For COUNT, direct=True and fresh private without retained effects
    induce the exact same offered raw projection law. Learned reuse or
    retained binding is a genuinely changed operation law and must be
    compared against this stronger direct/source baseline.
    """
    B=Builder(S,direct=direct);seen=set()
    for p,r in reuses:
        if p.post in seen:raise ValueError("actual single specified reuse policy per post")
        seen.add(p.post);B.reuse_plan(p,row=r)
    for p in reads:B.read_plan(p)
    seen=set()
    for j,r in heads:
        if j in seen:raise ValueError("actual unique head row per prior route")
        seen.add(j);B.head(j,r)
    return B.finish()

