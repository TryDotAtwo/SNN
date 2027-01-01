"""Private entity-node binding architecture over actual NBI/PGM.

NOT occurrence-entity reuse (which collapses a consecutive transition
chain to one bag). Each actual current role binds a PRIVATE entity,
relations store ordered prior/current entity tuples, and one actual
active entity tuple is retained independently of raw spelling/address.
Surface associations are set-valued and can alias different raw keys.
Fresh mention, same-address reuse, arbitrary relation-derived reuse,
and a selected emitted witness's retained effect are proper learned
alternatives. No supplied identity/ontology; actual raw complete-span
provider and renderer remain external paid components.

Arbitrary role arity. Noarg observed post is explicit neutral and
does not clear previous active entity. Actual reset empties all.
Generic PGM selectors/templates remain exact full fallback.
"""
from dataclasses import dataclass
from collections import defaultdict
from causal_native_package import index
from nominal_reification import Schema,point
from nominal_binding_kernel import Ref,Selector,Kernel,Launch
from nominal_binding_language import Effect,Emitter,Command,Post,Route,Model
from persistent_graph_program import Program,Template,Step,Guard
from persistent_incidence_memory import Spec
from persistent_incidence_rewrite import Rewrite,Rule
from rooted_pattern_contract import Pattern,Edge
from latent_stack_language import Tickets

@dataclass(frozen=True)
class Roles:
    prior:tuple
    current:tuple
    prior_types:tuple
    current_types:tuple

def roles(S,j):
    A=S.post[index(j,len(S.post))];Y=S.output(j)
    if Y is None:return None
    if len(set(Y))!=len(Y):raise ValueError("actual unique current role positions in entity event")
    X=tuple(i for i in range(len(A))if i not in Y)
    return Roles(X,Y,tuple(A[i]for i in X),tuple(A[i]for i in Y))

@dataclass(frozen=True)
class ReadPlan:
    pre:int
    source:int
    mode:int # 0 actual public source address,1 retained active entity,2 detached target bank
    render:object=None
    retained:bool=False
    bind_posts:tuple=()
    multiplicity:bool=True
    def __post_init__(self):
        if type(self.mode)is not int or self.mode not in(0,1,2)or type(self.retained)is not bool or type(self.bind_posts)is not tuple or tuple(sorted(set(self.bind_posts)))!=self.bind_posts or type(self.multiplicity)is not bool:raise ValueError("actual nominal entity read plan")
        if self.render is not None and(type(self.render)is not int or self.render<0):raise ValueError("actual outer render operation")
        if not self.retained and self.bind_posts:raise ValueError("actual retained effect requested only for retained witness")

class Builder:
    def __init__(self,S):
        if not isinstance(S,Schema):raise ValueError("actual complete typed provider interface")
        self.S=S;self.roles=tuple(roles(S,j)for j in range(len(S.post)));A=S.anchors;self.Etype={t:max(A,default=-1)+1+i for i,t in enumerate(A)}
        self.R=[];self.P=[];self.T=[];self.K=[];self.L=[];self.E=[];self.routes=[Route(X,(),point(0))for X in S.pre];self.posts=[];self.surface={};self.surface_guard={};self.active={};self.pending={};self.relation=[];self.fresh=[];self.reuse=[];self.terminal=[];self.base_commands=[]
        for t in A:
            e=self.Etype[t];r=self.edge((e,t));self.surface[t]=r;self.surface_guard[t]=self.pattern(Pattern((e,t),(Edge(r,((0,0),(1,1)),None),),()))
        for X in sorted({X for X in S.pre if X}):
            self.active[X]=self.edge(self.etypes(X));self.pending[X]=self.edge(self.etypes(X))
        for r in self.roles:
            if r is None:self.relation.append(None);continue
            if r.prior_types not in S.pre or r.current_types not in S.pre:raise ValueError("actual previous/current role signature belongs to declared pre routes")
            self.relation.append(self.edge(self.etypes(r.prior_types+r.current_types)))
        # Only occurrence edits, never raw anchor or entity deletion.
        # Clear old active marker, or both active/pending during commit.
        self.rewrites=(Rewrite((),tuple(Rule(r,(),())for r in self.active.values()),True),
                       Rewrite((),tuple(Rule(r,(),())for r in (*self.active.values(),*self.pending.values())),True))
        for j,r in enumerate(self.roles):
            A=S.post[j]
            if r is None:
                self.fresh.append(None);self.reuse.append(None);self.terminal.append(None);self.base_commands.append(());self.posts.append(Post(A,()));continue
            n=len(A);k=len(r.prior);m=len(r.current);T=A+self.etypes(r.prior_types);V=T+self.etypes(r.current_types)
            # Common old path: fresh if no learned reuse selected.
            # For first actual argument event there is no active prior;
            # fresh writes active directly. General linked event uses
            # a two-stage active->pending->active transaction so
            # successful reuse consumes old active, preventing fallback
            # fresh even if prior/current have the same type signature.
            stage=bool(k)
            f=self.kernel(Kernel(T,(self.template(self._write(j,True,stage)),),(),point()));self.fresh.append(f)
            a=self.kernel(Kernel(V,(self.template(self._write(j,False,stage)),),(),point()));self.reuse.append(a)
            z=self.kernel(Kernel(V,(self.template(self._write(j,False,False)),),(),point()));self.terminal.append(z)
            sel=self._active_selector(j)
            f0=self.launch(Launch(sel,f));cmd=[Command(tuple(range(n)),(f0,),point())]
            if stage:
                Q=Pattern(self.etypes(r.current_types),(Edge(self.pending[r.current_types],tuple((i,i)for i in range(m)),None),),tuple(range(m)))
                t=self.template(Template(self.etypes(r.current_types),(Step(5,(1,())),Step(1,(self.active[r.current_types],tuple(range(m)),1)))))
                q=self.kernel(Kernel(self.etypes(r.current_types),(t,),(),point()));l=self.launch(Launch(Selector(self.pattern(Q),(),tuple(Ref(1,i)for i in range(m))),q));cmd.append(Command((),(l,),point()))
            self.base_commands.append(tuple(cmd));self.posts.append(Post(A,tuple(cmd)))
    def etypes(self,T):return tuple(self.Etype[t]for t in T)
    def edge(self,types):j=len(self.R);self.R.append(tuple(types));return j
    def pattern(self,P):
        try:return self.P.index(P)
        except ValueError:j=len(self.P);self.P.append(P);return j
    def template(self,T):
        try:return self.T.index(T)
        except ValueError:j=len(self.T);self.T.append(T);return j
    def kernel(self,K):j=len(self.K);self.K.append(K);return j
    def launch(self,A):j=len(self.L);self.L.append(A);return j
    def _write(self,j,fresh,stage):
        r=self.roles[j];A=self.S.post[j];n=len(A);k=len(r.prior);m=len(r.current);X=tuple(range(n,n+k));Y=tuple(range(n+k,n+k+m));T=A+self.etypes(r.prior_types)
        if fresh:S=[Step(0,(t,))for t in self.etypes(r.current_types)]
        else:T+=self.etypes(r.current_types);S=[]
        for i,e,t in zip(r.current,Y,r.current_types):
            # Surface is a SET association. Repeated mentions don't
            # multiply unrelated transition counts. Private identity
            # is independent of raw spelling.
            g=Guard(self.surface_guard[t],((0,e),(1,i)),0,0)
            S.append(Step(1,(self.surface[t],(e,i),1),(g,)))
        S.append(Step(1,(self.relation[j],X+Y,1)))
        S.append(Step(5,(0 if stage else 1,())))
        S.append(Step(1,((self.pending if stage else self.active)[r.current_types],Y,1)))
        return Template(T,tuple(S))
    def _active_selector(self,j):
        r=self.roles[j];n=len(self.S.post[j]);k=len(r.prior);A=tuple(Ref(0,i)for i in range(n))
        if not k:return Selector(None,(),A)
        P=Pattern(self.etypes(r.prior_types),(Edge(self.active[r.prior_types],tuple((i,i)for i in range(k)),None),),tuple(range(k)))
        return Selector(self.pattern(P),(),A+tuple(Ref(1,i)for i in range(k)))
    def address_reuse(self,j):
        """Current raw anchors may select existing latent entity tuples
        with matching actual surface associations. Multiple actual
        entities/spellings allowed; no forced one-to-one coreference.
        """
        r=self.roles[index(j,len(self.roles))]
        if r is None or not r.prior:raise ValueError("actual linked post entity reuse")
        A=self.S.post[j];k=len(r.prior);m=len(r.current);T=self.etypes(r.prior_types+r.current_types)+r.current_types
        E=[Edge(self.active[r.prior_types],tuple((i,i)for i in range(k)),None)]
        E.extend(Edge(self.surface[t],((0,k+i),(1,k+m+i)),None)for i,t in enumerate(r.current_types))
        Q=Pattern(T,tuple(E),tuple(range(k+m)));B=tuple((k+m+i,p)for i,p in enumerate(r.current));O=tuple(Ref(0,i)for i in range(len(A)))+tuple(Ref(1,i)for i in range(k+m))
        return Selector(self.pattern(Q),B,O,True)
    def relation_reuse(self,j,source):
        """Prior ACTIVE entity tuple selects a compatible previous
        relation target tuple, regardless of current observed spelling.
        Subsequent effect attaches actual current raw roles to that
        same entity. This is a new alias hypothesis, not a label."""
        r=self.roles[index(j,len(self.roles))];q=self.roles[index(source,len(self.roles))]
        if r is None or q is None or not r.prior or q.prior_types!=r.prior_types or q.current_types!=r.current_types:raise ValueError("actual same typed source/target entity relation")
        A=self.S.post[j];k=len(r.prior);m=len(r.current);T=self.etypes(r.prior_types+r.current_types)
        E=(Edge(self.active[r.prior_types],tuple((i,i)for i in range(k)),None),Edge(self.relation[source],tuple((i,i)for i in range(k+m)),None))
        P=Pattern(T,E,tuple(range(k+m)));O=tuple(Ref(0,i)for i in range(len(A)))+tuple(Ref(1,i)for i in range(k+m))
        return Selector(self.pattern(P),(),O,True)
    def reuse_policy(self,j,selectors,row):
        """Proper shared choice: no-op=>fresh fallback; chosen
        selector with no prior witness=>fresh fallback. A successful
        learned reuse writes pending and consumes the unique old
        active marker, so the ordinary fresh path cannot run."""
        r=self.roles[index(j,len(self.roles))]
        if r is None or not r.prior or not isinstance(row,Tickets):raise ValueError("actual linked event reuse policy")
        A=self.S.post[j];O=[]
        for s in selectors:
            s.check(Program(Spec(tuple(self.R)),tuple(self.P),self.rewrites,tuple(self.T)),A,self.K[self.reuse[j]].types)
            O.append(self.launch(Launch(s,self.reuse[j])))
        row.check(len(O)+1)
        self.posts[j]=Post(A,(Command(tuple(range(len(A))),tuple(O),row),)+self.base_commands[j])
    def read_plan(self,p):
        """Actual relation projection over private nodes. Address mode
        marginalizes all entities with the queried spelling; active
        mode reads SAME retained variable; detached mode forgets
        source relation binding. Retained variant additionally carries
        active+target private tuple through actual rendered word."""
        S=self.S;X=S.pre[index(p.pre,len(S.pre))];q=self.roles[index(p.source,len(self.roles))]
        if q is None or p.mode in(0,1)and X!=q.prior_types:raise ValueError("actual typed source entity read")
        k=len(q.prior);m=len(q.current);T=list(self.etypes(q.prior_types+q.current_types));E=[Edge(self.relation[p.source],tuple((i,i)for i in range(k+m)),None)];B=[]
        if p.mode==0:
            for i,t in enumerate(X):
                v=len(T);T.append(t);E.append(Edge(self.surface[t],((0,i),(1,v)),None));B.append((v,i))
        elif p.mode==1 and X:
            E.append(Edge(self.active[X],tuple((i,i)for i in range(k)),None))
        # Output raw donor tuple: each current entity may mention
        # multiple actual public spellings, each is a genuine witness.
        words=[]
        for i,t in enumerate(q.current_types):
            v=len(T);T.append(t);words.append(v);E.append(Edge(self.surface[t],((0,k+i),(1,v)),None))
        active=[]
        if p.retained and X:
            if p.mode==1:active=list(range(k))
            else:
                for t in self.etypes(X):active.append(len(T));T.append(t)
                E.append(Edge(self.active[X],tuple((i,v)for i,v in enumerate(active)),None))
        target=tuple(range(k,k+m))if p.retained else()
        roots=tuple(active)+target+tuple(words);Q=Pattern(tuple(T),tuple(E),roots);s=Selector(self.pattern(Q),tuple(sorted(B)),tuple(Ref(1,v)for v in roots),p.multiplicity);U=tuple(T[v]for v in roots);effects=[];n0=len(active)+len(target)
        for j in p.bind_posts:
            r=self.roles[index(j,len(self.roles))]
            if r is None or r.prior_types!=X or r.current_types!=q.current_types:raise ValueError("actual retained entity effect compatible completed role signature")
            refs=tuple(Ref(1,i)for i in range(len(S.post[j])))+tuple(Ref(0,i)for i in range(n0))
            effects.append((j,Effect(self.terminal[j],refs,True)))
        i=len(self.E);self.E.append(Emitter(X,U,s,tuple(range(n0,len(roots))),p.render,tuple(effects)))
        r=self.routes[p.pre];self.routes[p.pre]=Route(X,r.emitters+(i,),r.row);return i
    def head(self,pre,row):
        r=self.routes[index(pre,len(self.routes))];self.routes[pre]=Route(r.types,r.emitters,row)
    def finish(self):
        P=Program(Spec(tuple(self.R)),tuple(self.P),self.rewrites,tuple(self.T))
        return Model(P,self.S.anchors,tuple(self.K),tuple(self.L),tuple(self.E),tuple(self.routes),tuple(self.posts))

@dataclass(frozen=True)
class Pilot:
    coupled:Model
    fresh:Model
    detached:Model
    @property
    def sizes(self):return tuple(len(M.wire())for M in(self.coupled,self.fresh,self.detached))

def pilot(S,pre,post,source,render,*,reuse_row=None,head_row=None,bind_posts=None):
    """One actual linked structural source offer, not a sweep.

    Existing same-address reuse is included because with all-fresh
    mentions the newly active entity has no prior outgoing relation;
    relation-neighbor reuse would otherwise be causally unreachable.
    The second reuse option can bind a DISTINCT raw spelling to the
    prior relation target. Coupled active read keeps the SAME emitted
    target entity through actual post effect. Symmetric positive
    initial tickets are merely one finite proper proposal, not
    fitted or a claim about true priors. Actual exact source fit and
    resource admission required by owner.

    Fresh control: exactly same active read shape, no private reuse
    or retained update. Under actual chronological fresh mention
    provider the active node has no old outgoing relation at its
    first use, so this reader is neutral (for declared source relation
    with nonempty prior roles). Detached-effect control: same reuse
    bank/read but no selected-witness terminal effect.
    """
    A=roles(S,post);Q=roles(S,source)
    if A is None or Q is None or not A.prior or A.prior_types!=Q.prior_types or A.current_types!=Q.current_types or S.pre[index(pre,len(S.pre))]!=A.prior_types:raise ValueError("actual compatible linked entity source proposal")
    r=Tickets(((0,1),(1,1),(2,1)))if reuse_row is None else reuse_row
    h=Tickets(((0,1),(1,1)))if head_row is None else head_row
    r.check(3);h.check(2)
    V=(post,)if bind_posts is None else tuple(bind_posts);Z=[]
    for mode in (0,1,2):
        B=Builder(S)
        if mode!=1:B.reuse_policy(post,(B.address_reuse(post),B.relation_reuse(post,source)),r)
        B.read_plan(ReadPlan(pre,source,1,render,mode==0,V if mode==0 else (),True))
        B.head(pre,h);Z.append(B.finish())
    return Pilot(*Z)

