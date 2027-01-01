"""Evidence-conditioned deterministic nominal binding (new proper law).

The observed completed word determines a UNIQUE actual matching
effect tuple among all positive prior render paths, or no such unique
tuple. Same-word path multiplicities affect emission probability but
NOT identity uniqueness. Older raw addresses and private names remain
distinct; no numerical private ID tie-break.

This is NOT an approximation to a stochastic NBI posterior. The raw
emission law is the same proper prior witness+old mixture at the
current world; after complete observation, graph update is a declared
deterministic operation from matching support, even if the actual old
branch could have emitted that word. If no unique matching effect,
common post commands themselves use unique-witness or explicit empty
fallback semantics. Resource refusal is not ambiguity. Exact
point/positive fixed-head-support training can factor every event.
"""
from dataclasses import dataclass
from causal_native_package import u,blob,Reader as Code,finish,index
from nominal_binding_language import Model as NBI,Filter as Base,Pending,_keys,_resolve,_available
from nominal_binding_kernel import apply_template,branches
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

@dataclass(frozen=True)
class Model:
    base:NBI
    def __post_init__(self):
        if not isinstance(self.base,NBI):raise ValueError("actual complete nominal deterministic effect component")
        M=self.base
        if any(len(r.terms)!=1 for k in M.kernels for r in (k.default,*(r for q,r in k.rows))):raise ValueError("unique update requires actual deterministic typed point kernels")
        if any(len(c.row.terms)!=1 for p in M.posts for c in p.commands):raise ValueError("unique update requires actual deterministic post command selections")
    def __getattr__(self,n):return getattr(self.base,n)
    def wire(self):return b"NDU1"+blob(self.base.wire())
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"NDU1":raise ValueError("actual deterministic evidence-conditioned nominal component")
        M=cls(NBI.read(R.blob()));finish(R,M.wire());return M
    def structural(self):
        # Positive emitter support matters to deterministic binding.
        # Numerical rates with same support do NOT affect state path.
        return (self.base.structural(),tuple(tuple(i for i,n in r.row.terms)for r in self.base.routes),tuple((k.default.terms[0][0],tuple(r.terms[0][0]for q,r in k.rows))for k in self.base.kernels),tuple(tuple(c.row.terms[0][0]for c in p.commands)for p in self.base.posts))
    def parameters(self):
        # All post/kernel rows are fixed proper points, no stochastic
        # parameter freedoms. Actual shared head rows may be fitted
        # with fixed positive support; support edit needs new replay.
        return tuple((("nominal_head",i),r.row)for i,r in enumerate(self.base.routes))

class Filter(Base):
    """One exact actual world under the NEW deterministic effect law.
    Inherit complete prior renderer normalization/prefix semantics,
    actual pending revision, and resource fail-stop. Scalar mass may
    be cut after every event for exact source head fitting.
    """
    def __init__(self,M,A,**kw):
        if not isinstance(M,Model):raise ValueError("actual decoded unique binding component")
        self.unique=M;super().__init__(M.base,A,**kw)
    def _point(self,W,k,args):
        M=self.M;o=M.kernels[k];j,r=o.selected(M.P,W,args,self.L)
        if len(r.terms)!=1:raise AssertionError("actual deterministic unique effect row")
        q=r.terms[0][0]
        return self._canon(W if not q else apply_template(M.P,W,o.templates[q-1],args,self.L))
    def _unique_launch(self,W,j,args):
        M=self.M;l=M.launches[j];o=M.kernels[l.kernel]
        if l.mode:
            # Declared positive deterministic all-match semantics
            # unchanged. This always returns exactly one successor.
            Q=branches(M.P,M.kernels,l,W,args,self.A,witnesses=self.witnesses,canon_records=self.canon_records)
            try:
                z,p=next(Q)
                if next(Q,None)is not None:raise AssertionError("actual one deterministic all-match world")
                return z
            finally:Q.close()
        chosen=None;ambiguous=False;Q=self._wit(l.selector,W,args,o.types)
        try:
            for X,n in Q:
                if not n:continue
                if chosen is None:chosen=X
                elif X!=chosen:
                    # Proven at least two distinct actual effect tuples.
                    # No need inspect further to decide uniqueness.
                    ambiguous=True;break
        finally:
            if hasattr(Q,"close"):Q.close()
        if chosen is not None and not ambiguous:return self._point(W,l.kernel,chosen)
        self.stats["fallback_ambiguous"if ambiguous else"fallback_empty"]+=1
        return W if l.empty is None else self._point(W,l.empty,args)
    def _commands_point(self,W,post,keys):
        M=self.M
        for c in M.posts[post].commands:
            j=c.row.terms[0][0]
            if not j:continue
            X=_resolve(W,keys);args=tuple(X[i]for i in c.refs)
            if any(h is None for h in args):raise ArithmeticError("actual protected public anchor arguments")
            W=self._unique_launch(W,c.launches[j-1],args)
        return W
    def observe(self,route,pre,word,old_mass,post,values,reset,*,pending=None,relative=True):
        self._ready();M=self.M;A=self.A;L=self.L
        if len(self.states)!=1 or type(word)is not bytes or type(reset)is not bool or type(relative)is not bool or not 0<old_mass[0]<=old_mass[1]<=1:raise ValueError("actual complete observed unique-binding event")
        if self.allowed is not None and not self.allowed(route,word):raise ValueError("actual observed stopped word domain")
        keys=_keys(M.posts[index(post,len(M.posts))].types,values,required=True);W,mu=next(iter(self.states.items()));H=Arena(L);Q=None
        try:
            B=A.bound(*old_mass);z=A.zero;chosen=None;ambiguous=False;postW=None;postargs=None
            if not reset:
                postW,postargs=W.ensure(keys,L);H.add(postW.cells)
            if pending is not None:
                pending.check(self,route,pre);Q=pending.rows
            else:Q=self.launch(route,pre)
            for b,p in Q:
                if b.world!=W:raise AssertionError("actual same one-world prior")
                if b.word is not None:
                    if b.word!=word:continue
                    p=A.div(p,B)
                    if not reset and not ambiguous and b.emitter is not None:
                        e=dict(M.emitters[b.emitter].effects).get(post)
                        if e is not None:
                            X=tuple((postargs if r.kind else b.args)[r.index]for r in e.refs)
                            key=e.kernel,X,e.terminal
                            if chosen is None:chosen=key;H.add(3+len(X))
                            elif chosen!=key:ambiguous=True
                z=A.add(z,p)
            if not z[1]:raise ArithmeticError("actual strict old reserve support")
            ratio=A.div(z,mu)if relative else None
            if pending is not None:pending.close()
            self.events+=1;self.revision+=1;self.stats["events"]+=1;self.stats["peak_worlds"]=1
            if reset:
                H.close();self._reset()
            else:
                if chosen is not None and not ambiguous:
                    k,X,terminal=chosen;Z=self._point(postW,k,X);self.stats["unique_render_effect"]+=1
                    if not terminal:Z=self._commands_point(Z,post,keys)
                else:
                    self.stats["ambiguous_render_effect"if ambiguous else"no_render_effect"]+=1
                    Z=self._commands_point(postW,post,keys)
                H.add(Z.cells+3);self.H.close();self.H=H;self.states={Z:z};H=None
            return ratio,z if reset else None
        except BaseException:
            self.valid=False
            if pending is not None:pending.close()
            raise
        finally:
            if hasattr(Q,"close"):Q.close()
            if H is not None:H.close()

def proposal(S,pre,post,source,render,*,head_row=None,same_address=True,read_mode=1,bind_posts=None):
    """Actual simple source-derived unique entity update proposal.
    Common post: unique same-address tuple else fresh, OR explicit
    always-fresh fallback. Active relational reads can then revisit
    a prior entity; all matching paths must agree to retain its effect.
    Generic Model permits arbitrary declared NBI patterns/renderers/
    deterministic templates and all-match rules, not just this read.
    """
    from nominal_entity_builder import Builder,ReadPlan,roles
    from latent_stack_language import Tickets
    from nominal_reification import point
    if type(same_address)is not bool:raise ValueError("actual unique fallback policy")
    r=roles(S,post);q=roles(S,source)
    if r is None or q is None or not r.prior or S.pre[index(pre,len(S.pre))]!=r.prior_types:raise ValueError("actual linked typed event proposal")
    B=Builder(S)
    if same_address:B.reuse_policy(post,(B.address_reuse(post),),point())
    P=(post,)if bind_posts is None else tuple(bind_posts)
    B.read_plan(ReadPlan(pre,source,read_mode,render,True,P,True))
    B.head(pre,Tickets(((0,1),(1,1)))if head_row is None else head_row)
    return Model(B.finish())

def dependencies(M,route,post):
    """Conservative actual per-event structural dependency tags.
    All declared menu alternatives, even currently inactive/empty,
    are included. Provider/schema changes require general replay.
    """
    M=M.base;U={("route",route),("post",post)};K=set();P=set();T=set();R=set()
    for i in M.routes[route].emitters:
        e=M.emitters[i];U.add(("emitter",i));U.add(("render",e.render))
        if e.selector.pattern is not None:P.add(e.selector.pattern)
        q=dict(e.effects).get(post)
        if q is not None:K.add(q.kernel)
    for j,c in enumerate(M.posts[post].commands):
        U.add(("command",post,j))
        for i in c.launches:
            U.add(("launch",i));q=M.launches[i];K.add(q.kernel)
            if q.empty is not None:K.add(q.empty)
            if q.selector.pattern is not None:P.add(q.selector.pattern)
    for k in K:
        U.add(("kernel",k));q=M.kernels[k];T.update(q.templates);P.update(x.pattern for x in q.probes)
    for j in T:
        U.add(("template",j))
        for s in M.P.templates[j].steps:
            P.update(g.observer for g in s.guards)
            if s.tag==5:R.add(s.args[0])
    U.update(("pattern",j)for j in P);U.update(("rewrite",j)for j in R)
    # No heterogeneous compare None/int across render tags.
    return tuple(sorted(U,key=repr))

def step(M,world,e,L,*,provider_token,owner_certified=False,renderer=None,allowed=None,witnesses=None,canon_records=0):
    """Thin exact source chart adapter. Prior World immutable and
    owner-certified same provider. e.prepare may bind actual renderer
    snapshot BEFORE launch, never its observed target. Return exact
    proper affine target a*B+h plus actual deterministic successor.
    """
    from joint_latent_parse import Arithmetic
    from deterministic_nominal_training import Step
    if owner_certified is not True:raise ValueError("actual complete same source provider binding")
    A=Arithmetic(L);F=Filter(M,A,provider_token=provider_token,owner_certified=True,renderer=renderer,allowed=allowed,witnesses=witnesses,canon_records=canon_records);Q=None
    try:
        if world.graph.spec!=M.base.P.spec:raise ValueError("actual same nominal prior graph schema")
        F.H.close();F.H.add(world.cells+3);F.states={world:A.one}
        if getattr(e,"prepare",None)is not None:e.prepare(F)
        Q=F.pending(e.route,e.pre);a=h=0
        for b,p in Q.rows:
            if p[0]!=p[1]:raise ArithmeticError("actual exact point prior row")
            if b.word is None:a+=p[0]
            elif b.word==e.word:h+=p[0]
        F.observe(e.route,e.pre,e.word,e.old_mass,e.post,e.values,e.reset,pending=Q,relative=False)
        Q=None;Z=next(iter(F.states));return Step(Z,a,h,dependencies(M,e.route,e.post))
    finally:
        if Q is not None:Q.close()
        F.close()

