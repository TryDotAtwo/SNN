"""Actual DGR/RBP causal structural proposal driver core (source only).

Use architecture's actual capture/writer schedule, typed binder/Op
factory, directed old target ledger, RLT row/gate and decoded replay.
No new semantic parser, no target span labels. Inverse word demands
come from actual continuation prefix compatibility and causal available
values; lookup inverse can compose keys not themselves predictive.
Arbitrary nested CONCAT/GET local inverse proof graph on finite actual
word values. Shared multi-use typed hole programs evaluated by exact
value-fiber joins, actual physical RBP code, then independent replay.
Own fragment stops on actual cursor mismatch/completion/new boundary;
fixed capture/writer trajectory certified by existing Structure.
Not a complete arbitrary program/route grammar optimizer.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from itertools import product
from heapq import heappush,heappop
from time import perf_counter
from math import prod
from predictive_state_operations import Refused,ticks
from causal_native_package import u,blob
from pst_memory_bridge import Gate,Opt,Transaction,Signature,EVENT_TYPES,event_args,ARG,APPLY,GET as TXGET
from pst_structured_memory_model import Expr,CUR,PREV,GET,CAT,KeySpec,INVALID,Builder
from pst_structured_memory_fit import schedule,minimum_fee
from role_binder_program import (Route,Structure,Model,Op,Port,Snapshot,writer,environment,operand_pool,
    binder_from_ports,inline,type_wire,OW,SOME,CONCAT,KEY,normalize_word)
from role_parametric_operations import Table,Call,equality_view,fit_all_rates
from role_binder_fit import Profile,Acc as _Acc,response,_bounds,replay,Plan,fit as role_fit,actual_positions
from dynamic_edit_compiler import ABSENT
from residual_inverse_witness import Value,Leaf,Apply,Hole,Primitive,Provider,Inverse,antiunify,proposed_skeletons
from residual_inverse_join import Domain,Row,Factor,FactorBank,solve as join_solve

LOOK=('lookup',0);CATOP=('apply',CONCAT)

class Acc(_Acc):
    # Counter.update on pair-iterable increments the *tuple* key;
    # actual complete profile updates from the mapping instead.
    def add(self,R):
        self.M.update(dict(R.matches));self.bad+=R.mismatches;self.potential+=R.potential;self.boundaries+=1;self.U+=R.support_upper

def _wire_len(z):return len(z.wire())
def _word(v):return normalize_word(v) if isinstance(v,Opt)else None

def roots_for(route,existing=()):
    A={e.wire():e for e in tuple(existing)+(Expr(CUR),Expr(PREV)) if not e.uses_get or route.key is not None}
    if route.key is not None:
        for e in (Expr(CUR),Expr(PREV)):
            z=Expr(GET,(e,));A[z.wire()]=z
    return tuple(A[k]for k in sorted(A,key=lambda k:(len(k),k)))

def _leaves(t):
    if isinstance(t,Leaf):yield t.provider
    elif isinstance(t,Apply):
        for c in t.children:yield from _leaves(c)
    elif isinstance(t,Hole):return
    else:raise ValueError('actual typed witness tree')

def _compile_tree(B,t,args,leaf,hole,memo):
    if t in memo:return memo[t]
    if isinstance(t,Leaf):r=leaf(t)
    elif isinstance(t,Hole):r=hole(t)
    else:
        A=tuple(_compile_tree(B,x,args,leaf,hole,memo)for x in t.children)
        if t.op==LOOK:
            if len(A)!=1:raise ValueError('actual lookup arity')
            k=B.value(APPLY,KEY,A[0],*args);r=B.value(TXGET,0,k)
        else:
            if type(t.op)is not tuple or t.op[0]!='apply':raise ValueError('installed actual typed primitive')
            r=B.value(APPLY,t.op[1],*A)
    memo[t]=r;return r

def compile_terms(terms):
    """Actual existing MTX1 binder compiler, arbitrary pure closed
    witness subtree over actual RBP ports/installed op IDs. Share exact
    repeated subtrees in same staged boundary snapshot."""
    T=tuple(terms);D={}
    for t in T:
        for p in _leaves(t):D[p.wire()]=p
    P=tuple(D[k]for k in sorted(D));B=Builder();A=tuple(B.value(ARG,i)for i in range(len(EVENT_TYPES)));V=inline(B,binder_from_ports(P),A);Q={p.wire():j for p,j in zip(P,V)};memo={}
    def no(t):raise ValueError('closed actual reusable binder term')
    return B.tx(tuple(_compile_tree(B,t,A,lambda z:Q[z.provider.wire()],no,memo)for t in T))

def compile_op(root,types):
    B=Builder();A=tuple(B.value(ARG,i)for i in range(len(EVENT_TYPES)));H=tuple(B.value(ARG,len(EVENT_TYPES)+i)for i in range(len(types)));memo={}
    def no(x):raise ValueError('actual formalized op has no unbound source leaf')
    z=_compile_tree(B,root,A,no,lambda t:H[t.id],memo);return Op(tuple(types),B.tx((z,)))

class InverseStore(dict):
    """Same actual ordered RBP writer uses D.__setitem__; exact inverse
    postings only of CURRENT live key/value rows, delete overwritten
    index. No target key is visible to deployment."""
    def __init__(self):super().__init__();self.rev=defaultdict(set);self.first=defaultdict(set)
    def __setitem__(self,k,v):
        old=self.get(k)
        if old is not None:
            for D,q in ((self.rev,(k[1],old)),(self.first,(k[1],old[0]))):
                D[q].remove(k)
                if not D[q]:del D[q]
        super().__setitem__(k,v);self.rev[k[1],v].add(k);self.first[k[1],v[0]].add(k)
    def clear(self):super().clear();self.rev.clear();self.first.clear()
    @property
    def records(self):return 3*len(self)+len(self.rev)+len(self.first)

def snapshots(S,route,B,W,inverse=False,external=0):
    D=InverseStore()if inverse else {};pk=INVALID;doc=-1
    for b in B:
        if b.doc!=doc:D.clear();pk=INVALID;doc=b.doc
        k=writer(route,b.word,b.previous,pk,b.event,D)
        n=D.records if inverse else 3*len(D);W.charge(1,S.fixed+external+n,'inverse_actual_writer_snapshot')
        yield b,Snapshot(b.word,b.previous,pk,None,D,W,S.fixed+external+n),D
        pk=k

def atom_terms(route,roots):
    """All actual existing causal expression/public ports, and
    installed total typed conversion into optional words when present.
    No source target literal as free provider."""
    E,P,I,D=environment(route);A=[]
    for p in operand_pool(roots,route):
        t=Leaf(p.sort,p)
        if p.sort==OW:A.append(t)
        for j,s in enumerate(E.ops):
            if s.inputs==(p.sort,)and s.output==OW:
                # Actual installed total optional-byte/word conversion
                # (no hidden future observed output). APP partial excluded.
                A.append(Apply(OW,('apply',j),(t,)))
    return tuple(dict.fromkeys(A))

def _join_tree(A):
    A=tuple(A)
    if not A:raise ValueError('nonempty actual word concatenation')
    if len(A)==1:return A[0]
    j=len(A)//2;return Apply(OW,CATOP,(_join_tree(A[:j]),_join_tree(A[j:])))

def prefix_witnesses(raw,start,end,atoms,W,records=0):
    """Inverse CONCAT of causal word atoms; all reachable observed
    prefix lengths, including strict longer final atom. No given target
    extent except causal interval ends when actual cursor overwritten.
    Min additive number of actual atom refs per endpoint, Pareto larger
    coverage/smaller ref count proposal. More ASTs may share better
    actual physical code: not a global grammar exclusion."""
    N=end-start
    if N<=0 or not atoms:return ()
    A={}
    for w,t in atoms:
        if w and w not in A:A[w]=t
    # Actual first-byte posting, no scan of mismatching atom starts.
    by=defaultdict(list)
    for w,t in A.items():by[w[0]].append((w,t))
    C={0:(0,None,None,None)};Q=[0];queued={0}
    while Q:
        i=heappop(Q)
        if i==N:continue
        c=C[i][0]
        for w,t in by.get(raw[start+i],()):
            n=min(len(w),N-i);W.charge(n+1,records+len(C)*4+len(Q),'inverse_actual_prefix_join')
            if raw[start+i:start+i+n]!=w[:n]:continue
            j=i+n;v=c+1;old=C.get(j)
            if old is None or v<old[0]:C[j]=(v,i,w,t)
            if j not in queued:queued.add(j);heappush(Q,j)
    R=[];best=None
    for j in sorted(C,reverse=True):
        if not j:continue
        c=C[j][0]
        if best is not None and c>=best:continue
        best=c;T=[];V=[];k=j
        while k:
            _,z,w,t=C[k];T.append(t);V.append(w);k=z
        R.append((b''.join(reversed(V)),_join_tree(reversed(T)),j))
    return tuple(R)

class LazyWordInverse(Inverse):
    """Native actual word algebra inverse graph (CONCAT splits, GET
    inverse through latest store at current context). Backward closure
    finite: subwords of demanded words and actual stored key contents.
    No grammar term search; actual local minimum tree proof in this
    offered algebra, not global arbitrary RBP operation optimum."""
    def __init__(self,targets,providers,route,event,D,W,external=0):
        self.R=route;self.e=event;self.store=D;self.atoms=tuple(p.value.value for p in providers);self.ctx=None
        if route.key is not None:
            w=next((_word(x)for x in self.atoms if _word(x)),None)
            if w is not None:self.ctx=route.key.key(w,event)[1]
        def cat(a):
            x,y=map(_word,a);return Opt(True,x+y)if x and y else Opt(False)
        def get(a):
            w=_word(a[0]);return Opt(False)if not w else Opt(True,D[route.key.key(w,event)])if route.key.key(w,event)in D else Opt(False)
        # Actual minimum single MTX APPLY/TXGET record costs (fixed
        # opcode and min reference bytes); local tree tariff proposal.
        catfee=1+len(u(3))+len(u(CONCAT))+2;getfee=1+len(u(2))+2+1+len(u(2+len(EVENT_TYPES)))+len(u(KEY))+1+len(EVENT_TYPES)
        P=[Primitive(CATOP,(OW,OW),OW,cat,catfee)]
        if route.key is not None and self.ctx is not None:P.append(Primitive(LOOK,(OW,),OW,get,getfee))
        super().__init__({OW:tuple(dict.fromkeys(tuple(x.value for x in targets)+self.atoms))},P,W,external=external)
    def preimages(self,p,target,proposal=False):
        w=_word(target)
        if not w:return
        if p.key==CATOP:
            for i in range(1,len(w)):
                self.W.charge(1,kind='inverse_native_concat_splits');yield Opt(True,w[:i]),Opt(True,w[i:])
        else:
            K=self.store.rev.get((self.ctx,w),())
            if self.R.key.content:
                for k in K:
                    q=Opt(True,k[2]);v=(q,)
                    if p.run(v)!=target:raise AssertionError('actual typed inverse lookup')
                    yield v
            elif K:
                # Any nonempty reachable operand suffices; cheapest
                # such proof starts at an actual nonempty causal atom.
                for q in self.atoms:
                    if _word(q):yield(q,)

@dataclass(frozen=True)
class Witnesses:
    """complete = full outer direct-profile scan only. Local inverse
    refusals counted separately; no arbitrary grammar completeness."""
    records:tuple
    terms:tuple
    direct:dict
    complete:bool
    stats:dict


def discover(S,route,B,roots,W):
    T=atom_terms(route,roots);binder=compile_terms(T);E,P,I,D0=environment(route);binder.validate(E,True);C={};rank={};direct={e:Acc()for e in roots};stats=Counter();complete=True
    # Actual local provider tree tariff for inverse proof ordering only.
    fee={t:len(compile_terms((t,)).wire())for t in T}
    try:
        for b,A,D in snapshots(S,route,B,W,True,len(C)*4):
            vals=binder.run(E,event_args(b.event),A,D0.__getitem__,ABSENT,True);atoms=[];providers=[]
            for t,v in zip(T,vals):
                w=_word(v)
                if w:atoms.append((w,t));providers.append(Provider(Value(OW,v),Leaf(OW,t),fee[t]))
            # Same trajectory direct existing causal word controls,
            # exact profile once; no separate whole-source replay now.
            for e in roots:
                q=e.run(b.word,b.previous,lambda x:None if route.key is None else D.get(route.key.key(x,b.event)))
                r=response(S,b,q,W,S.fixed+len(C)*4+sum(len(a.M)for a in direct.values()));direct[e].add(r);W.charge(0,S.fixed+len(C)*4+sum(len(a.M)for a in direct.values()),'inverse_direct_control_groups');stats['direct_profile_uses']+=1
            if b.pos>=b.end:continue
            raw=S.raw[b.doc];A0=prefix_witnesses(raw,b.pos,b.end,atoms,W,S.fixed+len(C)*4+D.records)
            targets={w:j for w,t,j in A0};known={w:t for w,t,j in A0}
            if route.key is not None and atoms:
                ctx=route.key.key(atoms[0][0],b.event)[1]
                for k in D.first.get((ctx,raw[b.pos]),()):
                    w=D[k];n=min(len(w),b.end-b.pos);W.charge(n+1,S.fixed+len(C)*4+D.records,'inverse_actual_store_demand')
                    if raw[b.pos:b.pos+n]==w[:n]:targets[w]=n
            # The lazy inverse target closure composes GET keys (which
            # need not predict the raw prefix) and CONCAT arbitrarily.
            if targets and providers:
                new_targets=tuple(w for w in targets if w not in known)
                if route.key is not None and new_targets:
                    Q=tuple(Value(OW,Opt(True,w))for w in new_targets);X=LazyWordInverse(Q,providers,route,b.event,D,W,S.fixed+len(C)*4+D.records).proofs(Q,providers)
                    stats['inverse_value_nodes']+=X.value_nodes;stats['inverse_edges']+=X.inverse_edges
                    if not X.complete:stats['inverse_local_partial']+=1
                    def unpack_tree(t):
                        if isinstance(t,Leaf):return t.provider # actual base closed term
                        return Apply(t.sort,t.op,tuple(unpack_tree(x)for x in t.children))
                    for v,t in X.trees.items():known[_word(v.value)]=unpack_tree(t)
                for w,t in known.items():
                    if w not in targets:continue
                    j=targets[w];u0=S.upper(b.doc,b.pos,b.pos+j);q=C.get(t)
                    if q is None:W.charge(0,S.fixed+len(C)*4+D.records+4,'inverse_witness_retain');C[t]=[u0,1]
                    else:q[0]+=u0;q[1]+=1
            stats['boundaries']+=1
    except (Refused,MemoryError,RecursionError)as e:complete=False;stats['reason']=str(e)
    # No raw words/keys retained in witness bank: only typed causal
    # provider terms and actual aggregate residual upper/count.
    A=tuple((t,v[0],v[1])for t,v in C.items())
    return Witnesses(A,T,{e:a.freeze()for e,a in direct.items()}if complete else{},complete,dict(stats))

@dataclass(frozen=True)
class Spec:
    root:object
    types:tuple
    domains:tuple
    op:Op
    priority:int


def formalize(s,base_terms,priority):
    """Actual multi-step witness topology, parameterize all causal
    leaves and antiunification holes by typed reusable term choices.
    Repeated holes tied, no answer literal. Actual operation/wire built
    from same MTX1 installed primitive bank.
    """
    if len(s.roots)!=1:raise ValueError('actual RBP optional-word root')
    ids={};types=[];domains=[]
    def go(t):
        if isinstance(t,(Leaf,Hole)):
            k=t;h=ids.get(k)
            if h is None:
                h=len(types);ids[k]=h;types.append(t.sort)
                src=s.examples[t.id]if isinstance(t,Hole)else(t,)
                domains.append(tuple(dict.fromkeys(tuple(src)+tuple(x for x in base_terms if x.sort==t.sort))))
            return Hole(t.sort,h)
        return Apply(t.sort,t.op,tuple(go(x)for x in t.children))
    t=go(s.roots[0]);op=compile_op(t,types);return Spec(t,tuple(types),tuple(domains),op,priority)


def specs(Wit,W,external=0):
    # Aggregate exact witness shapes before anti-unification. Support
    # rank only, not a posterior chance or global minimum.
    D={}
    P=proposed_skeletons((i,(t,),u0)for i,(t,u0,n)in enumerate(Wit.records))
    for u0,n,s in P:
        z=formalize(s,Wit.terms,u0);k=z.op.wire();q=D.get(k)
        if q is None:D[k]=z
        else:D[k]=Spec(q.root,q.types,tuple(tuple(dict.fromkeys(a+b))for a,b in zip(q.domains,z.domains)),q.op,max(q.priority,z.priority))
        W.charge(1,external+sum(sum(map(len,x.domains))+len(x.op.wire())for x in D.values()),'inverse_shared_specs')
    return tuple(sorted(D.values(),key=lambda x:(-F(x.priority,max(1,len(x.op.wire()))),len(x.op.wire()),x.op.wire())))


def _floor(x):return x.numerator//x.denominator
def _ceil(x):return -((-x.numerator)//x.denominator)
def _dyadic(x):
    if x<=0:return F(1)
    k=x.numerator.bit_length()-x.denominator.bit_length();q=F(1<<k)if k>=0 else F(1,1<<-k)
    return q if q<=x else q/2

def moments(P,scale,W):
    """Directed neutral odds quadratic lower for proper direct cursor:
    ln raw >= beta*(sum_match 1/p - active)- beta²/2*sum_match 1/p².
    Actual matched/mismatch source opportunities; no guessed gate.
    """
    R=-P.active*scale;U=0;H=-P.active*scale
    for p,n in P.matches:
        l,h=_bounds(p);R+=n*_floor(F(scale)/h);H+=n*_ceil(F(scale)/l);U+=n*_ceil(F(scale)/(l*l));W.charge(1,kind='inverse_neutral_moments')
    return R,U,H

class RawFactors:
    def __init__(self):self.D={};self.records=0;self.r=self.u=self.h=0;self.roles=set();self.boundaries=0
    def add(self,rows,role,scale,W,external):
        # Rows are (exact disjoint hole fiber masks, actual Profile).
        # Same observed target group profile factors can aggregate;
        # actual role equality shape retained independently for code.
        rr=tuple((tuple(m),tuple(sorted(p.matches)),p.mismatches)for m,p in rows);k=tuple(rr);z=self.D.get(k)
        if z is None:
            n=sum(len(m)+len(p.matches)*2+4 for m,p in rows)+1;W.charge(0,external+self.records+n,'inverse_profile_factor_retain');self.D[k]=[tuple(rows),1];self.records+=n
        else:z[1]+=1
        if role not in self.roles:W.charge(0,external+self.records+len(role),'inverse_role_shape_retain');self.roles.add(role);self.records+=len(role)
        self.boundaries+=1
        A=[moments(p,scale,W)for m,p in rows]
        if A:
            # Independent local slope proposal, tied program later.
            r,u,h=max(A,key=lambda z:z[0]);self.r+=max(0,r);self.u+=u if r>0 else 0;self.h+=max(0,max(x[2]for x in A))
    def fixed(self,alpha,bits,W,external=0):
        B=FactorBank(W,external+self.records)
        for rows,n in self.D.values():
            Q=[]
            for m,p in rows:
                l,h=p.value(alpha,bits,W);Q.append(Row(m,l,h))
            B.add(Factor(tuple(range(len(Q[0].masks)))if Q else(),tuple(Q),multiplicity=n))
        return B.factors()


def actual_role(values,types):
    D={};A=[]
    for v,t in zip(values,types):
        k=t,v;j=D.setdefault(k,len(D)+1);p=int(v.present)if type(t)is tuple and t[0]=='option'else -1;A.append((j,p))
    return tuple(A)

def build_factors(S,route,B,spec,W):
    """Actual staged typed values, one response per distinct VALUE
    tuple, not all program-term assignments. Fixed trajectory verified
    from actual RBP Structure. Role shape only opaque equality/presence;
    no raw captures retained by table key packet.
    """
    D=Domain(spec.domains);terms=tuple(dict.fromkeys(x for A in D.D for x in A));Tid={t:i for i,t in enumerate(terms)};T=tuple(t.sort for t in terms);binder=compile_terms(terms)
    # Validate actual executable Op and binder with architecture factory.
    X=Structure(route,binder,(0,)*len(T),(spec.op,),Table())
    if not X.fixed_trajectory:raise Refused('inverse candidate changes capture/effect trajectory; general replay required')
    E=X.E;O=X.schemas[0];params=X.params.__getitem__;R=RawFactors();scale=S.scale
    for b,A,M in snapshots(S,route,B,W,False,R.records+len(terms)):
        e=event_args(b.event);V=binder.run(E,e,A,params,ABSENT,True);F0=[]
        for h,L in enumerate(D.D):
            G={}
            for j,t in enumerate(L):
                v=V[Tid[t]];G[v]=G.get(v,0)|(1<<j);W.charge(1,S.fixed+R.records+len(G),'inverse_actual_typed_fibers')
            F0.append(tuple(G.items()))
        Q={};rows=[]
        for z in product(*F0):
            vals=tuple(v for v,m in z);mask=tuple(m for v,m in z);W.charge(1,S.fixed+R.records+len(rows)*(len(mask)+3),'inverse_actual_value_tuple')
            (q,)=spec.op.tx.run(O,e+vals,A,params,ABSENT,True);w=normalize_word(q)
            if w not in Q:Q[w]=response(S,b,w,W,S.fixed+R.records+len(rows)+len(Q))
            rows.append((mask,Q[w]))
        R.add(tuple(rows),actual_role(V,T),scale,W,S.fixed+len(terms))
    return D,terms,Tid,R


def actual_encoder(S,route,spec,terms,Tid,R,gate,W):
    old=S.old_cp;T=spec.types
    # Exact actual surrounding RBP fields. Binder minimum MTX1 wire
    # has no instruction records, one ULEB per output reference;
    # empty Table floor. No imagined sharing discount.
    bn=4+len(u(0))+len(u(len(T)))+len(T)
    fee0=4+len(blob(old))+4+len(blob(route.wire()))+len(u(bn))+bn+len(blob(bytes(len(T))))+len(u(1))+len(blob(spec.op.wire()))+len(blob(Table().wire()))+len(gate.wire())
    def lower(box):return fee0
    def encode(A):
        J=tuple(Tid[t]for t in A);B=compile_terms(A);rows={}
        for sh in R.roles:
            W.charge(1+len(J),S.fixed+R.records+len(rows),'inverse_actual_role_code')
            V=tuple(sh[j]for j in J);mode=bytes(p for t,(j,p)in zip(T,V)if type(t)is tuple and t[0]=='option');ports=tuple((type_wire(t),j)for t,(j,p)in zip(T,V));v=equality_view(mode,ports);ids={x:i for i,x in enumerate(v.vals)};c=Call(0,tuple(ids[x]for x in ports))
            if v.key in rows and rows[v.key]!=c:raise AssertionError('actual role equality key/call shape')
            rows[v.key]=c
        X=Structure(route,B,(0,)*len(T),(spec.op,),Table(tuple(rows.items())));return Model(old,X,gate).wire()
    return encode,lower

@dataclass(frozen=True)
class Proposal:
    cp:object
    lower:int
    upper:object
    raw:object
    status:str
    spec:object=None
    tickets:object=None


def propose_spec(S,route,B,spec,W,incumbent=0,cp_cap=None):
    D,T,I,R=build_factors(S,route,B,spec,W)
    if R.h<=0:return Proposal(None,incumbent,incumbent,None,'all local neutral derivative upper nonpositive in offered fixed route')
    beta=_dyadic(F(R.r,R.u))if R.r>0 and R.u>0 else F(1);gate=Gate(beta.denominator,beta.numerator)
    # Actual source exact fixed gate on disjoint cursor fragments,
    # equivalent to Bellman jump sum on fixed shadow capture/writer.
    F0=R.fixed(gate.rate,S.bits,W,S.fixed);encode,lower=actual_encoder(S,route,spec,T,I,R,gate,W)
    z=join_solve(D,F0,S.old_cp,encode,lower,S.bits,W,incumbent,cp_cap,S.fixed+R.records)
    return Proposal(z.cp,z.lower,z.upper,z.raw,z.status,spec,(gate.b,gate.a))


def direct_controls(S,route,Wit,W,incumbent=0,cp_cap=None,all_rates=False):
    """Strong same-route existing direct word/copy comparator, source
    derived actual rate and optional all positive gate rates by
    actual architecture fitter. No table
    rows or extra binder/operation records invented. Full selected
    decoded replay remains root authority.
    """
    best=incumbent;out=None
    for e,p in Wit.direct.items():
        # Retain writer if existing route has it (same causal trigger
        # and capture effects); unused table/bank omitted.
        R=Route(route.guard,route.key,route.writer,e,route.trigger);T=Structure(R,Transaction((),()),(),(),Table());prefix=b'RBP1'+blob(S.old_cp)+T.prefix()
        def encode(table,b,a):return prefix+blob(table.wire())+Gate(b,a).wire()
        r,u0,h=moments(p,S.scale,W)
        if h<=0:continue
        beta=_dyadic(F(r,u0))if r>0 and u0>0 else F(1);g=Gate(beta.denominator,beta.numerator)
        cp=encode(Table(),g.b,g.a);l,h=p.value(g.rate,S.bits,W);f=8*S.scale*(len(cp)-len(S.old_cp))
        if (cp_cap is None or len(cp)<=cp_cap)and l-f>best:best=l-f;out=Proposal(cp,best,h-f,(l,h),'source-derived direct control rate (other rates unresolved)',None,(g.b,g.a))
        if all_rates:
            z=fit_all_rates({b'':{}},S.bits,W,len(S.old_cp),len(prefix),encode,cp_cap,True,best,((g.b,g.a),),{b'':p})
            if z.cp is not None and z.lower>best:best=z.lower;out=Proposal(z.cp,z.lower,z.upper,z.raw,z.status,None,z.tickets)
    return out


def verify(S,P,W,resources,incumbent=0,progress=None):
    if P is None or P.cp is None:return None
    if W.cap-W.n<S.N:raise Refused('actual full decoded source replay named reserve')
    l,h=replay(P.cp,S,W,resources(W,S));a,b=P.raw
    if h<a or b<l:raise AssertionError('actual residual factor and decoded source replay disjoint')
    f=8*S.scale*(len(P.cp)-len(S.old_cp));lo=max(l,a)-f;hi=min(h,b)-f
    if lo<=incumbent:return None
    meta=dict(paid_lower=lo,paid_upper=hi,raw_lower=max(l,a),raw_upper=min(h,b),fee=f,bits=S.bits,composite=P.spec is not None,tickets=P.tickets)
    if progress:progress(P.cp,meta)
    return P.cp,lo,meta

class PacketOld:
    """Actual shared certified frozen DGR packet, source-only adapter
    to production RBP OverlayOnline. No candidate base-state clone,
    no second native traversal. Same actual document/target extent.
    """
    def __init__(self,S):self.S=S;self.d=0;self.i=0
    def document(self,d):self.d=d;self.i=0
    def reset(self):self.i=0
    def event(self,y):
        if self.S.raw[self.d][self.i]!=y:raise ValueError('actual same frozen source byte')
        return self.S.event(self.S.O[self.d]+self.i)
    def observe(self,y):
        if self.S.raw[self.d][self.i]!=y:raise ValueError('actual same frozen source target')
        q=self.S.interval(self.d,self.i);self.i+=1;return q
    def close(self):pass

def packet_replay(cp,S,W):
    """Independent actual decoded production RBP observer recurrence
    over every source byte, with exact same immutable old DGR packet.
    NOT a replay of precomputed proposal cursor profiles. The actual
    old law is observation-driven and frozen; reobserving the same
    DGR separately is unnecessary. Actual deployment uses native old
    reader, not this private source-only target lookup.
    """
    from role_old_law import OverlayOnline
    M=Model.read(cp)
    if M.old_cp!=S.old_cp:raise ValueError('same actual frozen DGR checkpoint')
    class Replay(OverlayOnline):
        def __init__(self):self.model=M;self.old=PacketOld(S);self.exact=False;self.reset()
    R=Replay();lo=hi=0;last=None;v=None
    for d,raw in enumerate(S.raw):
        R.old.document(d);R.reset()
        for i,y in enumerate(raw):
            W.charge(1,S.fixed+2+len(R.cap)+3*len(R.D),'inverse_decoded_shared_base_replay');_,(a,b)=R.observe_ratio(y);k=a,b
            if k!=last:v=ticks(a,S.bits)[0],ticks(b,S.bits)[1];last=k
            lo+=v[0];hi+=v[1]
        if R.old.i!=len(raw):raise AssertionError('actual decoded full source extent')
    return lo,hi

def verify_packet(S,P,W,incumbent=0,progress=None):
    if P is None or P.cp is None:return None
    if W.cap-W.n<S.N:raise Refused('actual full decoded source replay named reserve')
    l,h=packet_replay(P.cp,S,W);a,b=P.raw
    if h<a or b<l:raise AssertionError('actual inverse residual factors and decoded source replay intervals disjoint')
    f=8*S.scale*(len(P.cp)-len(S.old_cp));lo=max(l,a)-f;hi=min(h,b)-f
    if lo<=incumbent:return None
    meta=dict(paid_lower=lo,paid_upper=hi,raw_lower=max(l,a),raw_upper=min(h,b),fee=f,bits=S.bits,composite=P.spec is not None,tickets=P.tickets)
    if progress:progress(P.cp,meta)
    return P.cp,lo,meta

def role_refine(S,route,B,spec,assignment,W,incumbent=0,cp_cap=None,seed_tickets=()):
    """Actual architecture row/gate solver on SAME acquired Op/binder
    proposal. Context-dependent call selection and all positive gate
    widths, not another grammar sweep. No full raw replay here.
    """
    from role_binder_fit import collect_batch
    A=tuple(assignment);X=Structure(route,compile_terms(A),(0,)*len(A),(spec.op,),Table());P,D=collect_batch(S,B,(Plan(X),),W)[0]
    prefix=b'RBP1'+blob(S.old_cp)+X.prefix()
    def encode(table,b,a):return prefix+blob(table.wire())+Gate(b,a).wire()
    z=fit_all_rates(P,S.bits,W,len(S.old_cp),len(prefix),encode,cp_cap,True,incumbent,seed_tickets,D)
    return Proposal(z.cp,z.lower,z.upper,z.raw,z.status,spec,z.tickets)


def fit_source(S,routes,W,*,cp_cap=None,replay_seconds=0.0,progress=None,proposal_progress=None,route_limit=None,refine=False):
    """Actual bounded source route offer iterator yields (Route,
    positions or None, existing Expr roots, provenance). No repeated
    whole candidate replay: keep best directed complete profile offer
    and verify selected actual decoded CP once. Save OFF on partial.
    replay_seconds is an explicit measured/caller reservation, NOT a
    guarantee or fitted threshold. The same actual W/deadline charged.
    """
    if cp_cap is not None and cp_cap<len(S.old_cp):raise ValueError('actual incumbent hard cap')
    best=0;winner=None;control=0;stats=Counter();detail=[];status='complete actual visited residual menu; arbitrary programs/routes unresolved';original_end=W.end;original_cap=W.cap
    if replay_seconds<0:raise ValueError('actual replay reservation')
    W.end=original_end-replay_seconds
    if W.cap!=float('inf'):W.cap=max(W.n,W.cap-S.N)
    try:
        for route,positions,roots,origin in routes:
            if route_limit is not None and stats['routes']>=route_limit:status='explicit finite route offer limit; omitted routes unresolved';break
            if perf_counter()>=W.end:raise Refused('remaining full source replay reservation')
            Q=actual_positions(S,route,W)if positions is None else positions;U=S.guard_upper(Q)
            if U<=best:stats['route_raw_ceiling_excluded']+=1;continue
            B=schedule(S,Q,W);roots=roots_for(route,roots);t=perf_counter();stats['routes']+=1;Wit=discover(S,route,B,roots,W)
            rec=dict(origin=origin,boundaries=len(B),witness_shapes=len(Wit.records),source_profile_complete=Wit.complete,local_inverse_partial=Wit.stats.get('inverse_local_partial',0),discovery_seconds=perf_counter()-t,stats=Wit.stats)
            detail.append(rec);stats['witness_shapes']+=len(Wit.records)
            if not Wit.complete:status='resource partial witness discovery';break
            P=specs(Wit,W,S.fixed);rec['specs']=len(P);local=None;chosen=None
            # Existing nonneural same-route controls use complete actual
            # profiles. No duplicate candidate state replay.
            C=direct_controls(S,route,Wit,W,0,cp_cap)
            if C is not None:
                control=max(control,C.lower);rec['direct_control_lower']=C.lower
                if C.lower>best:best=C.lower;winner=C
            for spec in P:
                # Source-derived witness coverage/actual op fee ranks
                # proposal only. No exclusion of negative standalone
                # intermediate terms or alternative unoffered topology.
                stats['specs_visited']+=1
                z=propose_spec(S,route,B,spec,W,best,cp_cap)
                if z.cp is not None and z.lower>best:
                    best=z.lower;winner=z;local=z;chosen=spec;stats['profile_incumbents']+=1
                    if proposal_progress:proposal_progress(z.cp,dict(paid_lower=z.lower,paid_upper=z.upper,raw=z.raw,tickets=z.tickets,bits=S.bits,verified=False))
                if not z.status.startswith('complete')and 'resource partial'in z.status:status=z.status;break
            if refine and P and perf_counter()<W.end:
                # One actual acquired topology; role fit may recover
                # context-specific use even when global binding fails.
                spec=P[0]if chosen is None else chosen
                if local is not None:
                    M=Model.read(local.cp);A0=Plan(Structure(route,M.S.binder,M.S.modes,M.S.ops,Table()));from role_binder_fit import collect_batch
                    G,D=collect_batch(S,B,(A0,),W)[0];prefix=b'RBP1'+blob(S.old_cp)+A0.S.prefix()
                    def encode(table,b,a):return prefix+blob(table.wire())+Gate(b,a).wire()
                    q=fit_all_rates(G,S.bits,W,len(S.old_cp),len(prefix),encode,cp_cap,True,best,(local.tickets,),D)
                    z=Proposal(q.cp,q.lower,q.upper,q.raw,q.status,spec,q.tickets)
                else:z=role_refine(S,route,B,spec,tuple(A[0]for A in spec.domains),W,best,cp_cap)
                stats['role_refinement']+=1
                if z.cp is not None and z.lower>best:best=z.lower;winner=z;stats['profile_incumbents']+=1
            if refine and perf_counter()<W.end:
                C=direct_controls(S,route,Wit,W,control,cp_cap,True)
                if C is not None:
                    control=max(control,C.lower)
                    if C.lower>best:best=C.lower;winner=C
            rec['candidate_paid_lower']=best
    except (Refused,MemoryError,RecursionError)as e:status='resource partial proposal: '+(str(e)or type(e).__name__)
    finally:W.end=original_end;W.cap=original_cap
    verified=None
    if winner is not None:
        try:verified=verify_packet(S,winner,W,0,progress)
        except (Refused,MemoryError,RecursionError)as e:status='resource partial decoded replay: '+(str(e)or type(e).__name__)
    return (None if verified is None else verified[0]),dict(status=status,selected_paid_lower=0 if verified is None else verified[1],verified_meta=None if verified is None else verified[2],best_profile_paid_lower=best,direct_profile_control_lower=control,global_safe_upper=S.raw_upper,bits=S.bits,stats=dict(stats),routes=detail,work=W.n,peak_named=W.peak)
