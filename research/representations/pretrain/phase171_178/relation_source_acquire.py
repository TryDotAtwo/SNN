"""Exact weak-answer source acquisition for actual compact RHO1.
No gold internal labels. Complete finite actual cell-menu symbolic
route integrates weak_answer_witness; direct linked fact+head offers
reuse exact affected graph classes. All physical candidates priced
by actual compact wire and independently replayed before acceptance.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import product,zip_longest
from fractions import Fraction as F
from raw_relation_hypergraph import GraphBuilder,Numeric,infer
from compact_relation_overlay import Overlay,point
from raw_typed_answer import Planner
from broad_categorical_roles import row_tickets
from predictive_state_operations import Refused,ticks
from weak_answer_witness import Diagram,DiagramLimit,Frame,Replay,fit as witness_fit,proper_score

@dataclass(frozen=True)
class Event:
    old:object
    answer:bytes
    probabilities:tuple # actual old + static alternative probabilities of target
    count:int
    upper:int
    lower:int

def actual_keys(G,t,W,cap):
    """All alias-compatible actual argument tuples; no fake independent
    repeated slot. Structural upper support (some worlds impossible)."""
    V=tuple(sorted({i for i in t.args if i>=0}));dims=G.dims;n=1
    for v in V:
        n*=dims[v]
        if n>cap:raise Refused("actual relation cell support inventory")
    for x in product(*(range(dims[i])for i in V)):
        A=dict(zip(V,x));q=tuple(A[i]if i>=0 else -i-1 for i in t.args)
        W.charge(len(q)+1,n,"actual aliased operation cell support")
        yield t.op,q

class Source:
    def __init__(self,M,frames,W,records,bits,*,plans=None,source_token=None):
        if not isinstance(M,Overlay)or type(records)is not int or records<1 or type(bits)is not int or bits<2:raise ValueError("actual relation training source")
        self.M=M;self.frames=frames if isinstance(frames,(tuple,list))else tuple(frames);self.W=W;self.records=records;self.bits=bits;self.token=source_token
        I={};G=[];B=[];self.plan_reused=plans is not None;rawcount=0;used=0;builder_peak=0
        Q=((w,None)for w in self.frames)if plans is None else zip_longest(self.frames,plans)
        for w,P in Q:
            if w is None or plans is not None and P is None:raise ValueError("actual same input-only plan framing")
            source,query,answer=w
            if type(answer)is not bytes:raise ValueError("actual raw answer endpoint")
            # Teacher endpoint only BELOW construction of causal graph.
            builder=GraphBuilder(M,Planner.build(M.scheme,source,query,W)if P is None else P,records,W);g=builder.build();builder_peak=max(builder_peak,builder.n)
            j=I.get(g)
            if j is None:
                j=len(G);I[g]=j;G.append(g);B.append(Counter());used+=g.records+3
            old=M.base.row(source,query,W);k=(old,answer)
            if k not in B[j]:used+=len(answer)+len(old.extra)*2+4
            B[j][k]+=1;rawcount+=1
            if used>records:raise Refused("actual grouped relation source records")
            W.charge(1,used,"actual source graph equivalence grouping")
        self.graphs=tuple(G);self.N=rawcount;self.events=[];self.fkeys=[];self.hkeys=[];self.by_fact=defaultdict(list);self.by_head=defaultdict(list)
        self.exposure=Counter();self.label_counts=defaultdict(Counter);self.mode_counts=defaultdict(Counter);self.global_modes=Counter();self.base_upper=0;self.base_lower=0;self.group_upper=0
        for j,(g,C)in enumerate(zip(G,B)):
            A=[]
            for (old,y),n in C.items():
                p=tuple(r.prob(M.answers,y)for r in (old,*M.alternatives))
                if min(p)<=0:raise AssertionError("actual positive stopped answer reserve")
                l=ticks(min(p)/p[0],bits)[0];h=ticks(max(p)/p[0],bits)[1]
                if g.answer is None:l=h=0
                A.append(Event(old,y,p,n,h,l));self.base_upper+=n*h;self.base_lower+=n*l
                v=max(range(len(p)),key=lambda i:(p[i],-i));self.global_modes[v]+=n
            A=tuple(A);self.events.append(A)
            if g.answer is not None:
                # Same graph AND actual old row => same complete
                # proper answer law for every installed parameter.
                # Unrestricted empirical categorical MLE upper.
                T=Counter()
                for e in A:T[e.old]+=e.count
                for e in A:self.group_upper+=e.count*ticks(F(e.count,T[e.old])/e.probabilities[0],bits)[1]
            F0=set();H=set()
            for t in g.terms:
                out=H if t.out==g.answer else F0
                out.update(actual_keys(g,t,W,records))
            if F0&H:raise ValueError("actual separate fact/readout kernel identities")
            self.fkeys.append(tuple(sorted(F0)));self.hkeys.append(tuple(sorted(H)))
            for k in F0:self.by_fact[k].append(j)
            for k in H:self.by_head[k].append(j)
            for k in F0|H:
                for e in A:
                    self.exposure[k]+=e.count
                    if k in F0:self.label_counts[k][e.answer]+=e.count
                    else:
                        p=e.probabilities;v=max(range(len(p)),key=lambda i:(p[i],-i));self.mode_counts[k][v]+=e.count
            used+=len(F0)*3+len(H)*3+len(A)*len(M.answer_rows)+sum(len(k[1])+len(self.label_counts[k])+len(self.mode_counts[k])for k in F0|H)
            if used>records:raise Refused("actual tied source cell exposure records")
            W.charge(len(F0)+len(H)+len(A),used,"actual all-use cell incidence inventory")
        self.used=used;self.reserve=0;self.events=tuple(self.events);self.fkeys=tuple(self.fkeys);self.hkeys=tuple(self.hkeys)
        self.raw_upper=min(self.base_upper,self.group_upper)
        self.replay_named=max(builder_peak,max((g.records+sum(g.dims)+4*len(g.dims)+len(M.answer_rows)for g in G),default=1),1)
    def available(self):
        n=self.records-self.used-self.reserve
        if n<1:raise Refused("actual source retained records leave no inference/replay capacity")
        return n
    def nonold_fee_floor(self):
        """Actual mandatory RHO grammar/container lower for every
        non-old CP in this FIXED schema. No guessed operation size."""
        from causal_native_package import u,blob
        from raw_typed_answer import Bare,compact_scheme_wire,compact_types_wire
        M=self.M;S=M.scheme
        n=4+len(blob(M.old))+1
        if isinstance(M.base,Bare):
            n+=len(compact_scheme_wire(S))+len(u(M.values.K))+len(compact_types_wire(M.values,S.value_mode))
        else:
            B=M.base.scheme;n+=len(u(0 if S.max_nodes==B.max_nodes else S.max_nodes+1))+len(u(0 if S.max_scope==B.max_scope else S.max_scope+1))
        # Four mandatory counts, at least one alternative (tag plus
        # nonempty value/ref), one read schema and nonempty payload.
        n+=4+2+1+2
        return 8*(n-len(M.old))*(1<<self.bits)
    def fixed_nonold_upper(self):return self.raw_upper-self.nonold_fee_floor()
    def fee_lower(self,A):
        for k,r in A.items():
            if (self.M.final is None and k in self.by_head or self.M.final is not None and k[0]==-1)and any(r[1:]):
                return self.nonold_fee_floor()
        return 0
    def kernel(self,key):
        i,k=key
        if i==-1:
            if self.M.final is None:raise ValueError("actual support head absent")
            return self.M.final
        if type(i)is not int or not 0<=i<len(self.M.kernels):raise ValueError("actual parameter identity")
        return self.M.kernels[i]
    def menu(self,key,extra=None):
        """Finite actual offered rows: current, all deterministic,
        entropy-neutral uniform, actual weak endpoint exposure tickets.
        These are proposals, not inferred teacher latent assignments.
        Caller may offer arbitrary additional proper rows."""
        K=self.kernel(key);n=K.output;k=key[1];default=K.row(k);A=[default,*[point(i,n)for i in range(n)],(1,)*n]
        if key in self.by_fact:
            C=self.label_counts[key];N=sum(C.values())
            for c in C.values():
                if n!=2:raise ValueError("actual binary accept factor")
                A.extend(((c,N-c),(N-c,c)))
        else:
            C=self.global_modes if key[0]==-1 else self.mode_counts[key]
            p=tuple(C[i]for i in range(n))
            if any(p):A.append(p)
        if extra is not None:A.extend(extra(key,default)if callable(extra)else extra.get(key,()))
        B=[]
        for p in A:
            q=row_tickets(p)
            if len(q)!=n:raise ValueError("actual proper offered finite row type")
            if self.M.mode and key[0]!=-1 and q!=default:
                # Exact support semantics; canonical representative is
                # one of finite physical offers, no global code claim.
                q=tuple(int(x>0)for x in q)
            if q not in B:B.append(q)
        return tuple(B)
    def domains(self,extra=None):
        # Actual all-use exposure ordering, not expected hidden value.
        K=sorted(self.by_fact.keys()|self.by_head.keys(),key=lambda k:(-self.exposure[k],k))
        return {k:self.menu(k,extra)for k in K}
    def raw_graph(self,M,j,route="auto",L=None):
        g=self.graphs[j]
        if g.answer is None:return point(0,len(M.answer_rows))
        p,_=infer(M,g,Numeric(M.mode,L),self.W,self.available(),route)
        return p
    def score_graph(self,M,j,p):
        g=self.graphs[j]
        if g.answer is None:return 0,0
        p=tuple(M.output_weights(p));z=sum(p)
        if not z:return 0,0
        l=h=0
        for e in self.events[j]:
            q=sum(a*b for a,b in zip(p,e.probabilities))/z
            a,b=ticks(q/e.probabilities[0],self.bits);a=max(a,e.lower);b=min(b,e.upper)
            if a>b:raise ArithmeticError("actual probability score bounds inconsistent")
            l+=e.count*a;h+=e.count*b
            self.W.charge(len(p)+1,self.used,"actual all-use observed answer score")
        return l,h
    def replay(self,cp,*,route="auto",L=None):
        """Independently decode ordinary compact CP and rebuild actual
        input-only graph from EVERY raw frame. No private source IDs
        used as model parameters or teacher length."""
        if cp==self.M.old:X=None
        else:
            X=Overlay.read(cp)
            if X.old!=self.M.old or X.wire()!=cp:raise ValueError("actual canonical same old relation candidate")
        l=h=hits=0;n=0
        for source,query,y in self.frames:
            old=self.M.base.row(source,query,self.W)
            r=old if X is None else X.from_graph(X.graph(source,query,self.W,self.available()),old,self.W,self.available(),route,L)
            a,b=ticks(r.prob(self.M.answers,y)/old.prob(self.M.answers,y),self.bits);l+=a;h+=b;hits+=r.map(self.M.answers)==y;n+=1
            self.W.charge(1,self.used,"actual independent decoded relation source replay")
        if n!=self.N:raise AssertionError("actual complete source frame count")
        return Replay(cp,self.token,self.M.old,self.bits,n,(l,h)),hits

def symbolic(S,*,diagram_records,search_records,conflict_records,cp_cap,required_paid=0,extra=None,accept=None,pack=True,route="auto",active_only=False):
    """Complete all-combination search over the actual finite declared
    row menu when compiler/search complete. Unknown frames/branches
    remain unresolved, never treated as impossible or already scored."""
    M=S.M;W=S.W
    U=S.fixed_nonold_upper()if active_only else max(0,S.fixed_nonold_upper())
    if U<=required_paid:
        return dict(cp=None,paid=None,upper=U,complete=True,compiled=0,actual_groups=sum(map(len,S.events)),domains=0,stats={"fixed_schema_upper_exclusion":1},reason=None,scope="all fixed-schema mixtures plus actual mandatory physical code floor")
    free=S.available();diagram_records=min(diagram_records,free-S.replay_named)
    if diagram_records<1:raise Refused("actual symbolic plus independent replay named capacity")
    D=Diagram(S.domains(extra),W,diagram_records);F0=[];reason=None;done=0;events=tuple((j,e)for j,A in enumerate(S.events)for e in A)
    def resolve(k,row):
        if k not in D.ids:D.declare(k,S.menu(k,extra))
        return D.read(k)
    for j,e in events:
        try:
            r=M.symbolic_probability(S.graphs[j],e.old,D,resolve,e.answer,W,diagram_records,route)
            p=e.probabilities[0]
            def score(q):
                a,b=proper_score(p,q,S.bits);return max(a,e.lower),min(b,e.upper)
            r=D.law_root(r,score)
            F0.append(Frame(r,e.upper,e.lower,e.count));done+=1
        except (Refused,DiagramLimit,MemoryError,RecursionError)as err:
            reason=type(err).__name__+": "+str(err);break
    for j,e in events[done:]:F0.append(Frame(None,e.upper,e.lower,e.count))
    def build(A):
        cp=M.changed(A).compact_wire();return None if active_only and cp==M.old else cp
    def verify(cp):
        old=S.reserve;S.reserve+=diagram_records
        try:return S.replay(cp,route=route)[0]
        finally:S.reserve=old
    R=witness_fit(D,F0,len(M.old),S.bits,S.token,M.old,build,verify,(lambda A:S.nonold_fee_floor())if active_only else S.fee_lower,required_paid,records=search_records,conflict_records=conflict_records,price_cap=cp_cap,accept=accept,pack=pack,raw_upper=lambda p:S.raw_upper)
    return dict(cp=R.cp,paid=R.paid,upper=R.upper,complete=R.complete and done==len(events),search_complete=R.complete,compiled=done,actual_groups=len(events),domains=len(D.keys),stats=R.stats,reason=reason,
                active_only=active_only,scope="all combinations of complete declared actual finite cell menus if complete; other structures/tickets unresolved")


class CellVector(Numeric):
    """Exact semiring carrying the ONE emitted head's actual row key
    through factor elimination. Each value is scalar or a vector of
    head-input masses. No false independent argument approximation."""
    def __init__(self,mode,keys,W,records,L=None):
        super().__init__(mode,L);self.keys=tuple(keys);self.I={k:i for i,k in enumerate(keys)};self.W=W;self.records=records;self.n=len(keys)
        if not self.n or len({k[0]for k in keys})!=1:raise ValueError("actual one boundary head operation")
        self.op=keys[0][0]
    def cell(self,key,row,out):
        if key[0]!=self.op:return super().cell(key,row,out)
        self.W.charge(self.n,self.records,"actual latent query-cell basis")
        i=self.I[key];return tuple(F(j==i)for j in range(self.n))
    def add(self,a,b):
        if not isinstance(a,tuple)and not isinstance(b,tuple):return super().add(a,b)
        if not isinstance(a,tuple):
            if a:raise AssertionError("actual head vector cannot add independent scalar mass")
            return b
        if not isinstance(b,tuple):
            if b:raise AssertionError("actual head vector cannot add independent scalar mass")
            return a
        self.W.charge(self.n,self.records,"actual head cell vector sum")
        return tuple(super(CellVector,self).add(x,y)for x,y in zip(a,b))
    def mul(self,a,b):
        if not isinstance(a,tuple)and not isinstance(b,tuple):return super().mul(a,b)
        if isinstance(a,tuple)and isinstance(b,tuple):raise AssertionError("actual unique boundary head factor")
        if not isinstance(a,tuple):a,b=b,a
        self.W.charge(self.n,self.records,"actual head cell vector scale")
        return tuple(super(CellVector,self).mul(x,b)for x in a)
    def known_zero(self,x):return not any(x)if isinstance(x,tuple)else not x

def frontier(S,M,j,route="auto",L=None):
    """Exact head-input masses under current fact rows. There is ONE
    head factor. Its actual row key replaces output probabilities in
    the same elimination circuit; reuse for every candidate head row."""
    from raw_relation_hypergraph import Graph
    g=S.graphs[j]
    if g.answer is None:return ()
    A=S.hkeys[j];n=len(A);cap=S.available()//max(1,n)
    D=g.dims[:g.answer]+(1,)+g.dims[g.answer+1:]
    Q=Graph(D,g.terms,g.answer,g.fallback)
    if Q.records+sum(D)+4*len(D)+1>cap:return None # safe direct numeric fallback
    R=CellVector(M.mode,A,S.W,S.used+n,L);p,_=infer(M,Q,R,S.W,cap,route);p=p[0]
    if not isinstance(p,tuple):
        if p:raise AssertionError("actual head basis missing from positive world")
        p=(F(0),)*n
    return p

def weights(S,M,j,p,route="auto",L=None):
    G=S.graphs[j];K=len(M.answer_rows)
    if G.answer is None:return point(0,K)
    if p is None:return S.raw_graph(M,j,route,L)
    A=[F(0)]*K;R=Numeric(M.mode,L)
    for (i,k),v in zip(S.hkeys[j],p):
        if v:
            r=M.kernels[i].row(k)
            for z in range(K):A[z]=R.add(A[z],R.mul(v,R.cell((i,k),r,z)))
            S.W.charge(K,S.used+K,"actual exact query-head reprice")
    return tuple(A)

def offers(S,kind,extra=None,linked=()):
    """Finite complete SINGLE cell menu plus arbitrary caller linked
    multi-cell assignments. No global search-completeness claim."""
    D=S.by_fact if kind=="fact"else S.by_head;K=sorted(D,key=lambda k:(-S.exposure[k],k));A=[{}];seen={()}
    def emit(X):
        X={k:row_tickets(r)for k,r in X.items()if row_tickets(r)!=S.kernel(k).row(k[1])}
        if any(k not in D for k in X):raise ValueError("actual linked role parameter scope")
        for k,r in X.items():
            if len(r)!=S.kernel(k).output:raise ValueError("actual linked proper row type")
        z=tuple(sorted(X.items()))
        if z not in seen:
            seen.add(z);A.append(X);S.W.charge(len(X)+1,S.used+sum(len(q)+1 for q in A),"actual finite linked offer inventory")
    for k in K:
        for r in S.menu(k,extra):emit({k:r})
    for X in linked:emit(X)
    return tuple(A)

def affected(S,changes,kind):
    D=S.by_fact if kind=="fact"else S.by_head
    return tuple(sorted({j for k in changes for j in D[k]}))

def addscore(a,b):return a[0]+b[0],a[1]+b[1]
def diffscore(a,b):return a[0]-b[0],a[1]-b[1] # exact subtraction of grouped SUM endpoints

def final_offers(S,M,P,extra=None,linked=()):
    """Actual support keys determined by candidate inferred graph,
    not supplied teacher labels. A single support row menu plus
    pooled all-support raw-best proposal and caller linked offers."""
    if M.final is None:
        yield {};return
    C=defaultdict(Counter)
    for j,p in enumerate(P):
        if S.graphs[j].answer is None:continue
        k=(-1,tuple(int(x>0)for x in p))
        for e in S.events[j]:C[k][e.probabilities]+=e.count
    Q={};seen={()};yield {}
    for k in sorted(C,key=lambda x:(-sum(C[x].values()),x)):
        best=None
        modes=Counter()
        for p,n in C[k].items():modes[max(range(len(p)),key=lambda i:(p[i],-i))]+=n
        rows=list(S.menu(k,extra));z=row_tickets(tuple(modes[i]for i in range(M.final.output)))
        if z not in rows:rows.append(z)
        for r in rows:
            z=sum(r);l=h=0
            for p,n in C[k].items():
                q=sum(x*y for x,y in zip(r,p))/z;a,b=ticks(q/p[0],S.bits);l+=a*n;h+=b*n
                S.W.charge(len(r),S.used+len(C),"actual finite support-readout weak score")
            cand=(l,h,tuple(-x for x in r))
            if best is None or cand>best[0]:best=(cand,r)
            if r!=M.final.row(k[1]):
                z=((k,r),)
                if z not in seen:seen.add(z);yield {k:r}
        if best is not None and best[1]!=M.final.row(k[1]):Q[k]=best[1]
    z=tuple(sorted(Q.items()))
    if z not in seen:seen.add(z);yield Q
    for A in linked:
        Q={k:row_tickets(r)for k,r in A.items()if k in C and row_tickets(r)!=M.final.row(k[1])};z=tuple(sorted(Q.items()))
        if z not in seen:seen.add(z);yield Q

def linked(S,*,cp_cap,required_paid=0,extra=None,fact_offers=(),head_offers=(),support_offers=(),route="auto",L=None,accept=None,controls=True,active_only=False):
    """Direct finite linked offer search. Fact-only neutral trap avoided:
    every fact scenario evaluated with every finite head scenario, plus
    actual reachable support-head offers. Fact graph contraction shared
    across all heads via exact frontier, numeric sparse affected-graph
    fallback if vector preparation does not fit. Arbitrary multi-cell
    linked offers accepted. Unoffered combinations explicitly unresolved.
    """
    M=S.M;W=S.W
    U=S.fixed_nonold_upper()if active_only else max(0,S.fixed_nonold_upper())
    if U<=required_paid:
        return dict(cp=None,paid=None,hits=None,edits=None,complete=True,visited_upper=U,universal_mixture_upper=S.raw_upper,stats={"fixed_schema_upper_exclusion":1},reason=None,controls={},scope="all fixed-schema mixtures plus actual mandatory physical code floor")
    best=required_paid;winner=None;win_cp=None;win_paid=None;win_hits=None;stats=Counter();reason=None;upper=None;seen=set();seenbytes=0;cache=True;complete=False;arms={}
    def candidate(X,edits,P,raw_hint=None):
        nonlocal best,winner,win_cp,win_paid,win_hits,upper,cache,seenbytes
        cp=X.compact_wire();stats["physical_offers"]+=1
        if active_only and cp==M.old:stats["neutral_control_not_candidate"]+=1;return
        if cp_cap is not None and len(cp)>cp_cap:stats["physical_cap"]+=1;return
        if cache and cp in seen:return
        if cache:
            # Actual retained portable bytes (small source offers).
            if len(cp)+S.replay_named>S.available():
                seen.clear();cache=False;S.reserve-=seenbytes;seenbytes=0
            else:seen.add(cp);seenbytes+=len(cp);S.reserve+=len(cp)
        if cp==M.old:a=b=0
        elif raw_hint is not None:a,b=raw_hint
        else:
            a=b=0
            for j,p in enumerate(P):
                x,y=S.score_graph(X,j,p);a+=x;b+=y
        fee=8*(len(cp)-len(M.old))*(1<<S.bits);a-=fee;b-=fee;stats["exact_scored"]+=1;upper=b if upper is None else max(upper,b)
        if a<=best:return
        R,hits=S.replay(cp,route=route,L=L);l,h=R.raw;l-=fee;h-=fee
        if max(a,l)>min(b,h):raise ArithmeticError("actual frontier/direct compact replay disagreement")
        stats["independent_replays"]+=1
        if l>best:
            best=max(a,l);win_paid=(best,min(b,h));winner=dict(edits);win_cp=cp;win_hits=hits
            if accept is not None:accept(R,win_paid,required_paid)
    old_reserve=S.reserve
    try:
        F0=offers(S,"fact",extra,fact_offers);H0=offers(S,"head",extra,head_offers)
        retained=sum(1+sum(1+len(k[1])+len(r)for k,r in x.items())for x in (*F0,*H0))+4*len(S.graphs)*len(M.answer_rows)
        vector_store=2*sum(len(H)for H in S.hkeys)
        use_vectors=retained+vector_store+S.replay_named<=S.available()
        if retained+S.replay_named>S.available():raise Refused("actual linked menu plus independent replay named capacity")
        S.reserve+=retained+(vector_store if use_vectors else 0)
        # One base frontier computation per EXACT graph class.
        base=tuple(frontier(S,M,j,route,L)if use_vectors else None for j in range(len(S.graphs)))
        stats["base_frontiers"]=sum(p is not None for p in base);stats["numeric_fallback_graphs"]=sum(p is None for p in base)
        baseq=tuple(weights(S,M,j,p,route,L)for j,p in enumerate(base))
        basesc=tuple(S.score_graph(M,j,p)for j,p in enumerate(baseq))if M.final is None else None
        for f in F0:
            B=M.changed(f);changed={j:frontier(S,B,j,route,L)if use_vectors else None for j in affected(S,f,"fact")}
            stats["affected_fact_frontiers"]+=len(changed)
            def get(j):return changed[j]if j in changed else base[j]
            # Exact unchanged graph classes reused, including when
            # vector memory was refused and only numeric replay fits.
            q=list(baseq)
            qscore=list(basesc)if basesc is not None else None
            for j in changed:
                q[j]=weights(S,B,j,get(j),route,L)
                if qscore is not None:qscore[j]=S.score_graph(B,j,q[j])
            total0=None if qscore is None else (sum(a for a,b in qscore),sum(b for a,b in qscore))
            for h in H0:
                X=B.changed(h);edit={**f,**h};P=list(q);hint=total0
                for j in affected(S,h,"head"):
                    P[j]=weights(S,X,j,get(j),route,L)
                    if hint is not None:hint=addscore(diffscore(hint,qscore[j]),S.score_graph(X,j,P[j]))
                for z in final_offers(S,X,P,extra,support_offers):
                    A={**edit,**z};Y=X.changed(z)if z else X
                    candidate(Y,A,P,hint)
            stats["fact_scenarios"]+=1
        complete=True
    except (Refused,MemoryError,RecursionError,DiagramLimit)as e:reason=type(e).__name__+": "+str(e)
    finally:
        base=baseq=basesc=F0=H0=q=qscore=P=changed=None;seen.clear();S.reserve=old_reserve
    if winner is not None and controls:
        X=M.changed(winner)
        prior={};fee=8*(len(win_cp)-len(M.old))*(1<<S.bits);prior[win_cp]=dict(raw=(win_paid[0]+fee,win_paid[1]+fee),paid=win_paid,bytes=len(win_cp),hits=win_hits)
        for name,Y in (("matched_no_facts",X.no_facts()),("matched_query_only",X.query_only()),("plain_mixture",X.plain_mixture())):
            try:
                cp=Y.compact_wire()
                if cp not in prior:
                    R,hits=S.replay(cp,route=route,L=L);fee=8*(len(cp)-len(M.old))*(1<<S.bits);prior[cp]=dict(raw=R.raw,paid=(R.raw[0]-fee,R.raw[1]-fee),bytes=len(cp),hits=hits)
                arms[name]=prior[cp]
            except (Refused,MemoryError,RecursionError)as e:arms[name]=dict(reason=type(e).__name__+": "+str(e))
    return dict(cp=win_cp,paid=win_paid,hits=win_hits,edits=winner,complete=complete,visited_upper=upper,universal_mixture_upper=S.raw_upper,stats=dict(stats),reason=reason,controls=arms,
                active_only=active_only,scope="complete offered fact-scenario x head-scenario x actual single/pool support offers if complete; arbitrary unoffered joint row combinations/structures unresolved")

