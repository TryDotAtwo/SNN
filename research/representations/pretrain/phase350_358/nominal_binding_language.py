"""Proper stopped-event nominal binding memory component.

The public owner supplies ACTUAL causal prefix-free event provider and
positive old complete stopped-event law. NBI1 pays every typed route,
selector, operation, emission and post-observation effect. The outer
portable model must ALSO pay/verify actual provider and old CP; no
implicit grammar, learned role labels or unseen raw outcomes supplied.

An emission branch chooses a complete prior relational witness and
renders a stored opaque event word. The SAME actual private witness is
retained until observed event end and may bind to newly observed raw
anchors. Equal words with different semantic effects are NOT merged
prematurely. Empty read branch uses actual old stopped law, no
target-conditioned witness normalization. Source score is exact
positive sum of whole-path relative probabilities.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from causal_native_package import u,blob,Reader as Code,finish,index
from latent_stack_language import Tickets
from latent_rule_provenance import Arena
from joint_latent_parse import Refused,Arithmetic
from persistent_graph_program import Program
from rooted_pattern_contract import Ring
from nominal_binding_kernel import (World,Selector,Kernel,Launch,Ref,check_public,
                                    canonical,apply_template,branches,uint)

@dataclass(frozen=True)
class Effect:
    kernel:int
    refs:tuple # Ref kind0 retained witness arg, kind1 actual post-event external arg
    terminal:bool=False # replace common post commands, if actual effect selected
    def __post_init__(self):
        uint(self.kernel)
        if type(self.refs)is not tuple or any(not isinstance(r,Ref)for r in self.refs)or type(self.terminal)is not bool:raise ValueError("actual post-observation effect reference")
    def check(self,K,witness,post):
        o=K[index(self.kernel,len(K))];T=tuple((post if r.kind else witness)[index(r.index,len(post if r.kind else witness))]for r in self.refs)
        if T!=o.types:raise ValueError("actual retained binding/post effect signature")
    def wire(self):return u(self.kernel)+u(len(self.refs))+b"".join(r.wire()for r in self.refs)+bytes((int(self.terminal),))
    @classmethod
    def read(cls,R):
        k=R.uint();A=tuple(Ref.read(R)for _ in range(R.uint()));z=R.raw(1)[0]
        if z not in(0,1):raise ValueError("actual post effect terminal flag")
        return cls(k,A,bool(z))

@dataclass(frozen=True)
class Emitter:
    pre:tuple # actual typed pre-event context interface
    types:tuple # selector output witness types
    selector:Selector
    words:tuple # ordered actual public witness anchor arg positions
    render:object=None # actual outer paid render operation ID, None literal key fallback
    effects:tuple=() # (actual post route ID, Effect), chosen only after observed event
    def __post_init__(self):
        if type(self.pre)is not tuple or type(self.types)is not tuple or not isinstance(self.selector,Selector)or type(self.effects)is not tuple:raise ValueError("actual prior nominal witness emitter")
        [uint(t)for t in (*self.pre,*self.types)]
        if type(self.words)is not tuple:raise ValueError("actual ordered output/renderer binding ports")
        for j in self.words:index(j,len(self.types))
        if self.render is None:
            if len(self.words)!=1:raise ValueError("actual one literal/public-donor key fallback")
        else:uint(self.render)
        if tuple(sorted(set(j for j,e in self.effects)))!=tuple(j for j,e in self.effects)or any(not isinstance(e,Effect)for j,e in self.effects):raise ValueError("actual post-route effect alternatives")
    def check(self,M):
        self.selector.check(M.P,self.pre,self.types)
        if any(self.types[j]not in M.anchor_sorts for j in self.words):raise ValueError("actual render must use public raw anchors, not private entity IDs")
        for j,e in self.effects:e.check(M.kernels,self.types,M.posts[index(j,len(M.posts))].types)
    def wire(self):
        return _ints(self.pre)+_ints(self.types)+self.selector.wire()+_ints(self.words)+u(0 if self.render is None else self.render+1)+u(len(self.effects))+b"".join(u(j)+e.wire()for j,e in self.effects)
    @classmethod
    def read(cls,R):
        A,T,S,W=_ir(R),_ir(R),Selector.read(R),_ir(R);r=R.uint()
        return cls(A,T,S,W,r-1 if r else None,tuple((R.uint(),Effect.read(R))for _ in range(R.uint())))

def _ints(A):return u(len(A))+b"".join(map(u,A))
def _ir(R):return tuple(R.uint()for _ in range(R.uint()))

@dataclass(frozen=True)
class Command:
    refs:tuple # actual selected post-event external argument positions
    launches:tuple # outcome0 no-op; j+1 actual launch ID
    row:Tickets
    def __post_init__(self):
        if type(self.refs)is not tuple or type(self.launches)is not tuple or not isinstance(self.row,Tickets):raise ValueError("actual post-event command bank")
        [uint(j)for j in (*self.refs,*self.launches)];self.row.check(len(self.launches)+1)
    def check(self,M,types):
        T=tuple(types[index(j,len(types))]for j in self.refs)
        for j in self.launches:M.launches[index(j,len(M.launches))].check(M.P,M.kernels,T)
    def wire(self):return _ints(self.refs)+_ints(self.launches)+self.row.wire()
    @classmethod
    def read(cls,R):return cls(_ir(R),_ir(R),Tickets.read(R))

@dataclass(frozen=True)
class Post:
    types:tuple
    commands:tuple
    def __post_init__(self):
        if type(self.types)is not tuple or type(self.commands)is not tuple or any(not isinstance(c,Command)for c in self.commands):raise ValueError("actual learned post-event role signature")
        [uint(t)for t in self.types]
    def wire(self):return _ints(self.types)+u(len(self.commands))+b"".join(c.wire()for c in self.commands)
    @classmethod
    def read(cls,R):return cls(_ir(R),tuple(Command.read(R)for _ in range(R.uint())))

@dataclass(frozen=True)
class Route:
    types:tuple # only actual already observed raw anchor inputs
    emitters:tuple # outcome0 actual old reserve; j+1 actual emitter
    row:Tickets
    def __post_init__(self):
        if type(self.types)is not tuple or type(self.emitters)is not tuple or not isinstance(self.row,Tickets):raise ValueError("actual proper pre-event emission row")
        [uint(t)for t in (*self.types,*self.emitters)];self.row.check(len(self.emitters)+1)
        if self.row.terms[0][0]!=0:raise ValueError("actual strict old stopped-event reserve")
    def wire(self):return _ints(self.types)+_ints(self.emitters)+self.row.wire()
    @classmethod
    def read(cls,R):return cls(_ir(R),_ir(R),Tickets.read(R))

class Model:
    def __init__(self,P,anchor_sorts,kernels,launches,emitters,routes,posts):
        self.P=check_public(P,anchor_sorts);self.anchor_sorts=anchor_sorts;self.kernels=tuple(kernels);self.launches=tuple(launches);self.emitters=tuple(emitters);self.routes=tuple(routes);self.posts=tuple(posts);A=set(anchor_sorts)
        if not self.routes or not self.posts or any(not isinstance(k,Kernel)for k in self.kernels)or any(not isinstance(j,Launch)for j in self.launches)or any(not isinstance(e,Emitter)for e in self.emitters)or any(not isinstance(r,Route)or not set(r.types)<=A for r in self.routes)or any(not isinstance(p,Post)or not set(p.types)<=A for p in self.posts):raise ValueError("actual nominal provider route bank")
        for k in self.kernels:k.check(P)
        for j in self.launches:
            index(j.kernel,len(self.kernels))
            if j.empty is not None:index(j.empty,len(self.kernels))
        for e in self.emitters:
            if not set(e.pre)<=A:raise ValueError("actual only public pre-event context")
            e.check(self)
        for r in self.routes:
            if any(self.emitters[index(j,len(self.emitters))].pre!=r.types for j in r.emitters):raise ValueError("actual same pre-event emitter signature")
        for p in self.posts:
            for c in p.commands:c.check(self,p.types)
    def wire(self):
        return b"NBI1"+blob(self.P.wire())+_ints(self.anchor_sorts)+b"".join(u(len(A))+b"".join(x.wire()for x in A)for A in(self.kernels,self.launches,self.emitters,self.routes,self.posts))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"NBI1":raise ValueError("actual nominal binding component CP")
        P=Program.read(R.blob());S=_ir(R);A=tuple(tuple(T.read(R)for _ in range(R.uint()))for T in(Kernel,Launch,Emitter,Route,Post));M=cls(P,S,*A);finish(R,M.wire());return M
    def structural(self):
        """Same actual operation/action menu and route shape. Parameter
        row changes or support birth need appropriate source replay;
        this signature does NOT certify a fixed old branch support."""
        return (self.P.wire(),self.anchor_sorts,tuple((k.types,k.templates,k.probes,tuple(q for q,r in k.rows))for k in self.kernels),self.launches,self.emitters,tuple((r.types,r.emitters)for r in self.routes),tuple((p.types,tuple((c.refs,c.launches)for c in p.commands))for p in self.posts))
    def parameters(self):
        """Actual finite physical row simplex identities. Repeated uses
        are fresh draws of the SAME parameter row, not a persistent
        categorical value per public key. Persistent binding lives in
        actual graph world; no finite class labels supplied.
        """
        A=[]
        for j,r in enumerate(self.routes):A.append((("nominal_head",j),r.row))
        for j,k in enumerate(self.kernels):
            A.append((("nominal_kernel",j,-1),k.default))
            A.extend((("nominal_kernel",j,i),r)for i,(q,r)in enumerate(k.rows))
        for j,p in enumerate(self.posts):A.extend((("nominal_command",j,i),c.row)for i,c in enumerate(p.commands))
        return tuple(A)

@dataclass(frozen=True)
class Pending:
    world:World
    emitter:object # None old branch, actual emitter ID else
    word:object # None actual old stopped law, bytes actual prior stored word
    args:tuple # retained true witness handles in this exact world
    @property
    def cells(self):return 5+len(self.args)+(0 if self.word is None else len(self.word))

def _keys(types,V,*,required=False):
    V=tuple(V)
    if len(V)!=len(types)or any(w is not None and type(w)is not bytes for w in V)or required and any(w is None for w in V):raise ValueError("actual complete typed provider argument extent")
    return tuple(None if w is None else(t,w)for t,w in zip(types,V))

def _resolve(W,keys):
    D=dict(W.anchors);return tuple(None if k is None else D.get(k)for k in keys)

def _available(S,args):
    return all(args[j]is not None for v,j in S.bindings)and all(r.kind or args[r.index]is not None for r in S.outputs)

def _put(D,k,x,A,H,cells):
    if not x[1]:return
    if k in D:D[k]=A.add(D[k],x)
    else:H.add(cells(k));D[k]=x

class Filter:
    """Actual positive full correlated graph posterior over name-
    allocating effects. Optional exact alpha quotient; arbitrary
    complete concrete graph-world enumeration remains fallback.
    Provider-owned actual word validity depends only on causal
    pre-event context/type and candidate stored word, never target.
    """
    def __init__(self,M,A,*,provider_token,owner_certified=False,allowed=None,renderer=None,witnesses=None,canon_records=0):
        if not isinstance(M,Model)or provider_token is None or owner_certified is not True or type(canon_records)is not int or canon_records<0:raise ValueError("actual decoded complete nominal/provider binding")
        if renderer is None and any(e.render is not None for e in M.emitters):raise ValueError("actual paid outer render operation decoder required")
        self.M=M;self.A=A;self.L=A.L;self.provider_token=provider_token;self.allowed=allowed;self.renderer=renderer;self.witnesses=witnesses;self.canon_records=canon_records;self.H=Arena(self.L);self.states={};self.valid=True;self.events=0;self.revision=0;self.stats=Counter()
        try:self._reset()
        except BaseException:self.close();raise
    def _reset(self):
        self.H.close();self.states={};W=World.empty(self.M.P);self.H.add(W.cells+3);self.states[W]=self.A.one
    def _ready(self):
        if not self.valid:raise Refused("actual nominal filter invalidated")
    def close(self):
        self.valid=False;self.states.clear();self.H.close()
    def mass(self):
        self._ready();return self.A.sum(self.states.values())
    def _wit(self,S,W,args,T):
        if not _available(S,args):return iter(())
        return S.witnesses(self.M.P,W,args,T,self.L)if self.witnesses is None else self.witnesses(S,self.M.P,W,args,T,self.L)
    def _rendered(self,e,W,args,route):
        D={h:k for k,h in W.anchors}
        for X,n in self._wit(e.selector,W,args,e.types):
            K=tuple(D.get(X[j])for j in e.words)
            if any(k is None for k in K):raise ArithmeticError("actual raw output anchor not private handle")
            # Actual already paid provider can map compact stable
            # donor IDs and an ordered role tuple through one decoded
            # pure operation without storing another raw spelling
            # table. Every compatible prior render path contributes.
            # Render path metadata itself is not a future observer
            # here; only the SAME retained relational witness is.
            V=((K[0][1],1),)if self.renderer is None else self.renderer(route,e.render,K)
            if V is None:continue
            for w,z in V:
                if type(w)is not bytes or type(z)is not int and not isinstance(z,F)or z<=0:raise ValueError("actual positive finite prior render path")
                if self.allowed is None or self.allowed(route,w):
                    q=F(n)*F(z);self.L.charge()
                    if self.L.bits is not None and max(q.numerator.bit_length(),q.denominator.bit_length())>self.L.bits:raise Refused("actual render path weight limb")
                    yield X,q,w
    def launch(self,route,pre):
        """Positive UNNORMALIZED pending branches from whole current
        frontier. All available prior witnesses summed before target
        observed. The selected actual world/args remain retained.
        """
        self._ready();M=self.M;A=self.A;r=M.routes[index(route,len(M.routes))];keys=_keys(r.types,pre)
        for W,mu in self.states.items():
            args=_resolve(W,keys)
            for j,p in r.row.probs(A,("nominal_head",route)):
                q=A.mul(mu,p)
                if not j:yield Pending(W,None,None,()),q;continue
                k=r.emitters[j-1];e=M.emitters[k];n=F(0)
                for X,z,w in self._rendered(e,W,args,route):
                    n+=z;self.L.charge()
                    if self.L.bits is not None and max(n.numerator.bit_length(),n.denominator.bit_length())>self.L.bits:raise Refused("actual render path normalizer limb")
                if not n:yield Pending(W,None,None,()),q;continue
                # Same complete pure prior selector twice. This is
                # exact streaming normalization, not observed filtering.
                for X,z,w in self._rendered(e,W,args,route):
                    yield Pending(W,k,w,X),A.mul(q,A.number(z/n))
    def pending(self,route,pre):
        """Retained launch packet for actual prefix decoder.
        Caller-owned; do not mutate Filter until commit/discard."""
        pre=tuple(pre);H=Arena(self.L);D={}
        try:
            for b,q in self.launch(route,pre):_put(D,b,q,self.A,H,lambda b:b.cells+3)
            return PendingBank(self,route,pre,tuple(D.items()),self.events,self.revision,H)
        except BaseException:H.close();raise
    def _canon(self,W):
        Q,k=canonical(W,self.L,self.canon_records);self.stats[k]+=1;return Q
    def _effect(self,W,k,args):
        A=self.A;M=self.M;o=M.kernels[k];j,r=o.selected(M.P,W,args,self.L)
        for v,p in r.probs(A,("nominal_kernel",k,j)):
            yield self._canon(W if not v else apply_template(M.P,W,o.templates[v-1],args,self.L)),p
    def _commands(self,W,post,keys):
        """Run actual post-event commands in decoded order. All raw
        anchor identities fixed; re-resolve after each optional
        alpha renaming. No selected private witness name reused after
        it has actually become dead."""
        M=self.M;A=self.A;L=self.L;P=M.posts[post];H=Arena(L);D={W:A.one};H.add(W.cells+3)
        try:
            for j,c in enumerate(P.commands):
                Q={};J=Arena(L)
                try:
                    for Z,mu in D.items():
                        V=_resolve(Z,keys);args=tuple(V[i]for i in c.refs)
                        if any(h is None for h in args):raise ArithmeticError("actual protected observed raw anchors")
                        for z,p in c.row.probs(A,("nominal_command",post,j)):
                            q=A.mul(mu,p)
                            if not z:_put(Q,Z,q,A,J,lambda X:X.cells+3);continue
                            launch=M.launches[c.launches[z-1]]
                            for X,t in branches(M.P,M.kernels,launch,Z,args,A,witnesses=self.witnesses,canon_records=self.canon_records):_put(Q,X,A.mul(q,t),A,J,lambda X:X.cells+3)
                    H.close();H=J;D=Q;J=None
                finally:
                    if J is not None:J.close()
            yield from D.items()
        finally:H.close()
    def _post(self,b,post,keys):
        W,args=b.world.ensure(keys,self.L);A=self.A;H=Arena(self.L)
        try:
            H.add(W.cells+3)
            e=None if b.emitter is None else dict(self.M.emitters[b.emitter].effects).get(post)
            if e is None:
                for X,q in self._commands(self._canon(W),post,keys):yield X,q
                return
            V=tuple((args if r.kind else b.args)[r.index]for r in e.refs)
            for Z,p in self._effect(W,e.kernel,V):
                if e.terminal:yield Z,p;continue
                for X,q in self._commands(Z,post,keys):yield X,A.mul(p,q)
        finally:H.close()
    def observe(self,route,pre,word,old_mass,post,values,reset,*,pending=None,relative=True):
        """Actual complete stopped event. Relative upper/lower source
        mass from exact positive joint law. Post route is first
        known AFTER complete observation; no current gold structure.
        Reset drops proper unobserved post effects (integrate to1).
        """
        self._ready();M=self.M;A=self.A;L=self.L
        if type(word)is not bytes or type(reset)is not bool or type(relative)is not bool or not 0<old_mass[0]<=old_mass[1]<=1:raise ValueError("actual positive complete old stopped-event probability")
        if self.allowed is not None and not self.allowed(route,word):raise ValueError("actual observed word outside declared stopped event domain")
        keys=_keys(M.posts[index(post,len(M.posts))].types,values,required=True);H=Arena(L);D={};z=A.zero;Q=None
        try:
            B=A.bound(*old_mass)
            if pending is not None:
                pending.check(self,route,pre);Q=pending.rows
            else:Q=self.launch(route,pre)
            for b,p in Q:
                if b.word is not None:
                    if b.word!=word:continue
                    p=A.div(p,B)
                z=A.add(z,p)
                if reset:continue
                for W,q in self._post(b,post,keys):_put(D,W,A.mul(p,q),A,H,lambda W:W.cells+3)
            if not z[1]:raise ArithmeticError("strict old reserve lost")
            ratio=A.div(z,self.mass())if relative else None
            if pending is not None:pending.close()
            self.events+=1;self.revision+=1
            self.stats["peak_worlds"]=max(self.stats["peak_worlds"],len(D));self.stats["events"]+=1
            if reset:
                H.close();self._reset()
            else:
                if not D:raise ArithmeticError("actual proper post-event instrument lost mass")
                if A.precision is None and not hasattr(A,"parameter") and A.sum(D.values())!=z:raise ArithmeticError("actual proper post-event mass conservation")
                self.H.close();self.H=H;self.states=D;H=None
            return ratio,z if reset else None
        except BaseException:
            self.valid=False
            if pending is not None:pending.close()
            raise
        finally:
            if hasattr(Q,"close"):Q.close()
            if H is not None:H.close()
    def cut_point(self):
        """Exact positive source factor cut when the COMPLETE declared
        frontier has coalesced to one actual world. Return its total
        mass factor; caller MUST retain/multiply every emitted cut
        root. Replace only common mass by one, not world or parameters.
        No division and no independence claim for multiple worlds.
        """
        self._ready()
        if len(self.states)!=1:return None
        W,z=next(iter(self.states.items()));self.states={W:self.A.one};self.revision+=1
        return z
    def normalize(self):
        """Exact point inference only. Source positive path product
        normally retained until reset for tied symbolic training."""
        self._ready();A=self.A
        if A.precision is not None or hasattr(A,"parameter"):raise ValueError("actual exact numeric point normalization only")
        z=self.mass();self.states={W:A.div(p,z)for W,p in self.states.items()};self.revision+=1

class PendingBank:
    def __init__(self,F,route,pre,rows,event,revision,H):
        self.F=F;self.route=route;self.pre=pre;self.rows=rows;self.event=event;self.revision=revision;self.H=H;self.valid=True
    def check(self,F,route,pre):
        F._ready()
        if not self.valid or self.F is not F or self.route!=route or self.pre!=tuple(pre)or self.event!=F.events or self.revision!=F.revision:raise ValueError("actual same uncommitted prior launch")
    def close(self):
        self.valid=False;self.rows=();self.H.close()
    def prefix_law(self,prefix,old_prefix,old_next,render,*,owner_certified=False):
        """Actual owner prefix-free word renderer and stopped old row
        on extended raw alphabet. No target-length oracle. Prefix
        mass for old branch is actual prior stopped-event prefix.
        Literal branch is active iff observed prefix matches. At
        completed cutoff caller must commit before next prediction.
        """
        self.F._ready()
        if not self.valid or owner_certified is not True or self.event!=self.F.events or self.revision!=self.F.revision:raise ValueError("actual live committed provider prefix")
        A=self.F.A;prefix=tuple(prefix);Q=tuple(old_next)
        if len(Q)!=257 or not 0<=old_prefix[0]<=old_prefix[1]<=1 or any(not 0<=q[0]<=q[1]<=1 for q in Q):raise ValueError("actual complete old next-symbol row")
        B=A.bound(*old_prefix);D=[A.zero]*257;z=A.zero
        for b,p in self.rows:
            if b.word is None:
                p=A.mul(p,B);z=A.add(z,p)
                for y,q in enumerate(Q):D[y]=A.add(D[y],A.mul(p,A.bound(*q)))
                continue
            w=tuple(render(self.route,b.word))
            if w[:len(prefix)]!=prefix:continue
            if len(w)<=len(prefix):raise ValueError("actual complete span cutoff must commit")
            y=index(w[len(prefix)],257);z=A.add(z,p);D[y]=A.add(D[y],p)
        if not z[0]:raise Refused("actual positive prefix denominator unresolved")
        return tuple(A.div(q,z)for q in D)

