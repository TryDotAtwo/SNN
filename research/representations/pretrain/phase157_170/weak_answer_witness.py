"""Anonymous finite typed operation witnesses, weak observed-answer learning.

Compiler is a training representation, not a new model format. Every physical
choice is one GLOBAL finite variable; repeated uses of the same cell share it.
Pure typed calls may return an actual variable-dependent law/value diagram.
This covers bounded variable-arity calls, branches, and state represented as
an immutable value. No answer is an input to the graph/operation compiler.

The shared ordered multi-valued decision diagram (MDD) is an alternative to
whole-program replay. Score targets enter ONLY at terminal proper readouts.
Across reset frames use exact graded threshold conflicts and a fractional
hitting-set dual: no common assignment achieving all thresholds => at least
one deficit. This is a source upper, not an internal-label or transfer proof.
Finite offered domains only; general full replay/explicit unresolved fallback.
All work/records are named logical counters, not Python/limb/RSS guarantees.
"""
from dataclasses import dataclass
from collections import Counter
from heapq import heappush, heappop
from itertools import count
from fractions import Fraction as F
from predictive_state_operations import Refused,ticks
from semantic_shared_renewal_io import Unresolved

class DiagramLimit(RuntimeError):pass


def checked_interval(x):
    a,b=x
    if type(a)is not int or type(b)is not int or a>b:raise ValueError('directed integer ticks')
    return a,b

@dataclass(frozen=True)
class Branch:
    v:int
    ch:tuple

class Diagram:
    """Variables ordered by actual parameter IDs; options actual hashable
    typed immutable values. 'read' exposes exactly one coherent choice.
    Public argument/constant values should include actual type tags wherever
    the decoded model distinguishes values (e.g. bool vs int)."""
    def __init__(self,domains,W,records):
        self.keys=list(domains);self.options=[tuple(domains[k])for k in self.keys];self.frozen=False
        if any(not a or len(set(a))!=len(a)for a in self.options):raise ValueError('finite distinct actual choices')
        self.ids={k:i for i,k in enumerate(self.keys)}
        self.W=W;self.cap=records;self.A=[];self.term={};self.unique={};self.value={};self.reads={}
        self.base=len(self.keys)+sum(map(len,self.options));self.records=self.base
        self.check(0)
    def check(self,extra=0,work=1,kind='witness diagram'):
        if self.records+extra>self.cap:raise DiagramLimit('named witness records')
        self.W.charge(work,records=self.records+extra,kind=kind)
    def declare(self,k,options):
        A=tuple(options)
        if k in self.ids:
            if self.options[self.ids[k]]!=A:raise ValueError('same actual tied cell requires same domain')
            return self.ids[k]
        if self.frozen:raise ValueError('finite witness carrier already frozen')
        if not A or len(set(A))!=len(A):raise ValueError('finite distinct actual options')
        self.check(2+len(A),len(A),'source-demanded cell declaration');v=len(self.keys)
        self.keys.append(k);self.options.append(A);self.ids[k]=v;self.records+=2+len(A);return v
    def freeze(self):self.frozen=True
    def valid(self,r):
        if type(r)is not int or not 0<=r<len(self.A):raise ValueError('actual diagram ID')
        return r
    def top(self,r):
        b=self.A[self.valid(r)];return len(self.keys) if b is None else b.v
    def leaf(self,x):
        r=self.term.get(x)
        if r is not None:return r
        self.check(3);r=len(self.A);self.A.append(None);self.term[x]=r;self.value[r]=x;self.records+=3;return r
    def mk(self,v,ch):
        ch=tuple(ch)
        if not 0<=v<len(self.keys)or len(ch)!=len(self.options[v])or any(self.top(x)<=v for x in ch):raise ValueError('ordered actual witness branch')
        if len(set(ch))==1:return ch[0]
        k=(v,ch);r=self.unique.get(k)
        if r is not None:return r
        self.check(2+len(ch));r=len(self.A);self.A.append(Branch(v,ch));self.unique[k]=r;self.records+=2+len(ch);return r
    def read(self,k):
        v=self.ids[k]
        if v not in self.reads:
            r=self.mk(v,tuple(self.leaf(x)for x in self.options[v]));self.check(1);self.reads[v]=r;self.records+=1
        return self.reads[v]
    def at(self,r,v,j):
        b=self.A[r]
        if b is None or b.v>v:return r
        if b.v<v:raise ValueError('cofactor must follow ordering')
        return b.ch[j]
    def choose(self,v,branches,memo=None):
        """Exact substitution branches[x_v](x), even if a branch reads an
        EARLIER/same physical choice. Ordinary mk(v,branches) is not correct
        in that case."""
        if memo is None:memo={}
        B=tuple(branches)
        if len(B)!=len(self.options[v]):raise ValueError('actual selector width')
        k=(v,B);q=memo.get(k)
        if q is not None:return q
        self.check(len(memo),len(B),'witness ordered substitution')
        w=min(map(self.top,B))
        if w<v:
            q=self.mk(w,tuple(self.choose(v,tuple(self.at(r,w,j)for r in B),memo)for j in range(len(self.options[w]))))
        else:q=self.mk(v,tuple(self.at(r,v,j)for j,r in enumerate(B)))
        self.check(len(memo)+1);memo[k]=q;return q
    def select(self,key,branches):return self.choose(self.ids[key],branches)
    def lift(self,roots,fn):
        """Compile one actual pure variable-arity call. fn(args) -> diagram
        ID for the value, including tied read/choice or decoded deterministic
        operation. It must not inspect hidden gold, mutable source or call ID
        unless that is an actual encoded input. Repeated arguments preserve
        alias/equality. The callback needs no inverse-semantic template."""
        memo={};sub={}
        def go(A):
            if A in memo:return memo[A]
            self.check(len(memo)+len(sub)+len(A),max(1,len(A)),'witness typed apply')
            v=min((self.top(r)for r in A),default=len(self.keys))
            if v==len(self.keys):q=self.valid(fn(tuple(self.value[r]for r in A)))
            else:q=self.choose(v,tuple(go(tuple(self.at(r,v,j)for r in A))for j in range(len(self.options[v]))),sub)
            self.check(len(memo)+len(sub)+1);memo[A]=q;return q
        return go(tuple(roots))
    def point(self,r,assignment):
        while self.A[r]is not None:
            b=self.A[r];self.W.charge(1,kind='actual witness replay path');r=b.ch[assignment[b.v]]
        return self.value[r]
    def nodes(self,r,p):
        """Reachable terminals AND live actual variable counts under a box;
        p maps ordered id -> choice index."""
        stack=[self.valid(r)];seen=set();T=set();V=Counter()
        while stack:
            self.check(len(stack)+len(seen)+len(T)+len(V),1,'box witness reachable nodes')
            x=stack.pop()
            if x in seen:continue
            seen.add(x);b=self.A[x]
            if b is None:T.add(x)
            elif b.v in p:stack.append(b.ch[p[b.v]])
            else:V[b.v]+=1;stack.extend(b.ch)
        return T,V
    def restrict(self,r,p,memo=None):
        """Canonical exact cofactor; optional, may refuse instead of
        materializing many nodes. Same resulting ID certifies equality."""
        if memo is None:memo={}
        if r in memo:return memo[r]
        b=self.A[self.valid(r)]
        self.check(len(memo),1,'answer witness cofactor')
        if b is None:q=r
        elif b.v in p:q=self.restrict(b.ch[p[b.v]],p,memo)
        else:q=self.mk(b.v,tuple(self.restrict(c,p,memo)for c in b.ch))
        self.check(len(memo)+1);memo[r]=q;return q
    def law_root(self,root,score):
        """Score only AFTER answer-blind graph compilation. score(actual
        terminal value) -> directed gain ticks against same positive old
        conditional full-answer law. This is not a training proof trace."""
        return self.lift((root,),lambda x:self.leaf(checked_interval(score(x[0]))))

@dataclass(frozen=True)
class Frame:
    root:object # exact score diagram ID, or None if not yet compiled
    upper:int   # safe raw gain upper for ANY choice, even unknown frame
    lower:object=None # optional safe raw lower for ANY choice
    multiplicity:int=1
    def __post_init__(self):
        if type(self.upper)is not int or self.lower is not None and (type(self.lower)is not int or self.lower>self.upper)or type(self.multiplicity)is not int or self.multiplicity<1:raise ValueError('actual frame score bounds')

@dataclass(frozen=True)
class Goal:
    root:int
    tier:int
    weight:int
    frame:int

@dataclass(frozen=True)
class BoxUpper:
    raw:int
    conflict_debit:int
    variables:tuple
    suggested:tuple
    cores:tuple
    complete_conflicts:bool

class ConflictOracle:
    """Satisfiability of graded frame thresholds. Equal physical parameters
    stay equal; no per-frame/per-use independent optimizer is accepted.
    'compatible' is exact or explicitly refuses; never treats refusal UNSAT."""
    def __init__(self,D,frames,records):
        self.D=D;self.frames=tuple(frames);self.W=D.W;self.cap=records
        if self.cap<0:raise ValueError('declared conflict records')
        self.base=len(self.frames)
    def check(self,n=0,work=1,kind='weak answer conflict'):
        if n+self.base>self.cap:raise DiagramLimit('named conflict records')
        self.D.check(n+self.base,work,kind)
    def compatible(self,goals,p):
        D=self.D;memo=set();path=dict(p);mrecords=0
        # Repeated same-root thresholds combine by strongest tier.
        R={}
        for g in goals:R[g.root]=max(g.tier,R.get(g.root,g.tier))
        def visit(A):
            nonlocal mrecords
            B=[]
            for r,t in A:
                b=D.A[r]
                while b is not None and b.v in p:r=b.ch[p[b.v]];b=D.A[r]
                if b is None:
                    if D.value[r][1]<t:return False
                else:B.append((r,t))
            if not B:return True
            C={}
            for r,t in B:C[r]=max(t,C.get(r,t))
            K=tuple(sorted(C.items()))
            self.check(2*len(R)+mrecords+2*len(path)+2*len(K),len(A)+len(K),'threshold product state')
            if K in memo:return False
            v=min(D.top(r)for r,t in K)
            for j in range(len(D.options[v])):
                path[v]=j
                if visit(tuple((D.at(r,v,j),t)for r,t in K)):return True
                del path[v]
            self.check(2*len(R)+mrecords+2*len(path)+2*len(K)+1);memo.add(K);mrecords+=2*len(K)+1;return False
        ok=visit(tuple(sorted(R.items())))
        return tuple(sorted(path.items()))if ok else None
    def independent(self,p):
        D=self.D;U=0;goals=[];V=Counter()
        for i,f in enumerate(self.frames):
            if f.root is None:U+=f.multiplicity*f.upper;continue
            T,A=D.nodes(f.root,p);V.update(A)
            vals=sorted({checked_interval(D.value[r])[1]for r in T})
            if not vals or vals[-1]>f.upper:raise ValueError('unsafe supplied frame upper')
            U+=f.multiplicity*vals[-1]
            self.check(len(goals)+len(vals)+len(V),len(vals),'graded answer levels')
            for a,b in zip(vals,vals[1:]):goals.append(Goal(f.root,b,(b-a)*f.multiplicity,i))
        return U,goals,V
    def upper(self,p,stop_at=None,pack=True):
        """At any box, U - sum of certified conflict weights is a valid upper.
        Each goal is s_i^upper>=tier. Deficit U_i-s_i is the sum of the tier
        increments whose goals fail. Each unsatisfiable conjunction C forces
        at least one failure. Dual capacities are the tier increments, counted
        ONCE even for overlapping conflicts. Feasible dual, not LP optimality.
        Optional packing refusal returns already proved upper, not exclusion."""
        U,G,V=self.independent(p);B=0;cs=[];suggested=();done=True
        if not pack or stop_at is not None and U<=stop_at:return BoxUpper(U,0,tuple(V.most_common()),(),(),True)
        rem={i:g.weight for i,g in enumerate(G)}
        try:
            while rem and (stop_at is None or U-B>stop_at):
                self.check(len(G)+len(rem)+sum(map(len,cs)),1,'dual graded conflict pass')
                A=[];last=None;bad=None
                for i in sorted(rem,key=lambda i:(-rem[i],i)):
                    q=self.compatible((G[j]for j in (*A,i)),p)
                    if q is None:bad=A+[i];break
                    A.append(i);last=q
                if last is not None:suggested=last
                if bad is None:break
                # Optional deletion minimization; only complete unsat accepted.
                for j in tuple(bad):
                    if len(bad)>1:
                        H=[x for x in bad if x!=j]
                        if self.compatible((G[x]for x in H),p)is None:bad=H
                d=min(rem[j]for j in bad);B+=d
                for j in bad:
                    rem[j]-=d
                    if rem[j]==0:del rem[j]
                cs.append(tuple((G[j].frame,G[j].tier,d)for j in bad))
        except (DiagramLimit,Refused,MemoryError,RecursionError):done=False
        return BoxUpper(U-B,B,tuple(V.most_common()),suggested,tuple(cs),done)
    def score(self,A):
        L=H=0;known=True
        for f in self.frames:
            if f.root is None:
                H+=f.multiplicity*f.upper
                if f.lower is None:known=False
                else:L+=f.multiplicity*f.lower
            else:
                a,b=checked_interval(self.D.point(f.root,A));L+=a*f.multiplicity;H+=b*f.multiplicity
        return (L if known else None),H

@dataclass(frozen=True)
class Priced:
    cp:bytes
    raw:tuple # trusted exact aggregate score of THIS actual selected row/code

@dataclass(frozen=True)
class Replay:
    cp:bytes
    source_token:object
    old_token:object
    bits:int
    frames:int
    raw:tuple
    complete:bool=True

@dataclass(frozen=True)
class Fit:
    cp:object
    assignment:object
    paid:object
    upper:object
    complete:bool
    stats:dict


def fit(D,frames,old_bytes,bits,source_token,old_token,build,verify,fee_lower,
        required_paid,*,records,conflict_records,default=None,price_cap=None,
        accept=None,pack=True,raw_upper=None,variable_order=None,paid_upper=None):
    """Best witnessed robust lower vs a FIXED strongest incumbent upper.

    build(actual immutable assignment mapping)->actual canonical portable CP
    (or Priced with trusted full actual aggregate score of this selected CP)
    or None ONLY for certified illegal physical assignment. Unknown => Refused.
    Optional late fitted rows belong to this deterministic materializer menu,
    not an assertion of optimality over every possible row/ticket bank.
    fee_lower(partial choices mapping)->safe minimum *incremental bits ticks*
    among all completions, not a frozen old fee if joint code can shrink.
    verify(decoded CP)->Replay bound same full actual source, independent
    decoder/score, actual conditional whole-answer law. Root controls raw.
    raw_upper(optional partial ordered-ID->option-index) additional independently
    proved raw bound (e.g. free readout). paid_upper(partial) can jointly
    tighten physical fee + raw likelihood (e.g. each distinct row count).
    None/refusal means not tightened; never a resource exclusion.
    accept called only on independently verified strict winner vs fixed
    required_paid; a new larger LOWER does not certify it beats prior CP UPPER.
    Unknown/uncompiled frames and resource-refused branches remain unresolved.
    """
    if type(old_bytes)is not int or old_bytes<0 or type(bits)is not int or bits<2 or type(required_paid)is not int:raise ValueError('actual physical score contract')
    D.freeze();O=ConflictOracle(D,frames,conflict_records);W=D.W;S=1<<bits;n=len(D.keys)
    if default is None:default=(0,)*n
    default=tuple(default)
    if len(default)!=n or any(type(j)is not int or not 0<=j<len(D.options[v])for v,j in enumerate(default)):raise ValueError('actual seed choices')
    def mapping(p):return {D.keys[v]:D.options[v][j]for v,j in p.items()}
    def bound(p):
        d=fee_lower(mapping(p))
        if type(d)is not int:raise ValueError('integer physical fee lower')
        x=O.upper(p,stop_at=max(required_paid,best)+d,pack=pack)
        u=x.raw
        if raw_upper is not None:
            try:
                r=raw_upper(p)
                if r is not None:
                    if type(r)is not int:raise ValueError('directed raw upper ticks')
                    u=min(u,r)
            except (DiagramLimit,Refused,MemoryError,RecursionError):pass
        u-=d
        if paid_upper is not None:
            try:
                r=paid_upper(p)
                if r is not None:
                    if type(r)is not int:raise ValueError('directed paid upper ticks')
                    u=min(u,r)
            except (DiagramLimit,Refused,MemoryError,RecursionError):pass
        return u,x
    root_f=fee_lower({})
    if type(root_f)is not int:raise ValueError('integer physical fee lower')
    root_u=sum(f.upper*f.multiplicity for f in O.frames)-root_f
    best=required_paid;best_cp=best_A=best_score=None;H=root_u;closed=None
    Q=[];serial=count();stats=Counter();seen=set();qrecords=0;current=None;cache=True
    frame_count=sum(f.multiplicity for f in O.frames)
    def settled(u):
        nonlocal closed
        closed=u if closed is None else max(closed,u)
    def point(p,suggested=()):
        A=list(default)
        for v,j in suggested:A[v]=j
        for v,j in p.items():A[v]=j
        return tuple(A)
    def candidate(A,force=False):
        nonlocal best,best_cp,best_A,best_score,cache
        # Optional point cache; drop it rather than refuse exact scoring.
        if cache and A in seen and not force:return None
        if cache and qrecords+(len(seen)+1)*(n+1)>records:
            seen.clear();cache=False;stats['point_cache_dropped']+=1
        D.check(qrecords+len(seen)*(n+1)+n+1,1,'actual answer candidate')
        if cache:seen.add(A)
        wire=build(mapping(dict(enumerate(A))));stats['physical_offers']+=1
        proved=None
        if isinstance(wire,Priced):proved=checked_interval(wire.raw);wire=wire.cp
        if wire is None:return None
        if type(wire)is not bytes:raise ValueError('actual CP bytes')
        if price_cap is not None and len(wire)>price_cap:return None
        fee=8*(len(wire)-old_bytes)*S;lo,hi=O.score(A)
        if proved is not None:
            a,b=proved
            if a>hi or lo is not None and b<lo:raise ValueError('actual priced aggregate vs diagram discrepancy')
            lo=a if lo is None else max(a,lo);hi=min(b,hi)
        hi-=fee
        if lo is not None:lo-=fee
        # Reuse compiled semantics to screen bad offers BEFORE independent
        # full source replay. Unknown leaves must use direct on force, budget
        # permitting; no repeated replay for known noncompetitive points.
        if hi<=max(best,required_paid):return hi
        if lo is None or lo<=max(best,required_paid):
            if not force:return hi
            if proved is not None or all(f.root is not None for f in O.frames):return hi
        R=verify(wire);stats['independent_replays']+=1
        if not isinstance(R,Replay)or not R.complete or R.cp!=wire or R.source_token!=source_token or R.old_token!=old_token or R.bits!=bits or R.frames!=frame_count:raise Refused('independent source replay incomplete/mismatched')
        a,b=checked_interval(R.raw);a-=fee;b-=fee
        if (lo is not None and b<lo)or a>hi:raise ValueError('compiled/direct answer score disagreement')
        a=max(a,lo)if lo is not None else a;b=min(b,hi)
        # Actual independent source LOWER is the acceptance authority.
        independent=R.raw[0]-fee
        if independent>required_paid and a>best:
            best=a;best_cp=wire;best_A=A;best_score=(a,b);stats['verified_lower_improvements']+=1
            if accept is not None:accept(R,best_score,required_paid)
        return b
    def push(p,limit):
        nonlocal qrecords
        selfcost=2+len(p)*2
        if qrecords+selfcost+len(seen)*(n+1)>records:raise DiagramLimit('answer search frontier')
        D.check(qrecords+selfcost+len(seen)*(n+1),1,'answer box enqueue')
        heappush(Q,(-limit,next(serial),tuple(sorted(p.items())),selfcost));qrecords+=selfcost
    def depth(p,inherited):
        """Streaming one path exact fallback; the caller retains the whole
        ancestor's safe U until every child completes. On refusal no frontier
        mass is lost. The current Python recursion/physical AS remain external."""
        if inherited<=max(best,required_paid):settled(inherited);return
        D.check(qrecords+len(seen)*(n+1)+2*len(p),1,'depth answer fallback')
        u,X=bound(p);u=min(u,inherited);stats['depth_boxes']+=1
        if u<=max(best,required_paid):settled(u);return
        A=point(p,X.suggested)
        if len(p)==n:
            a=candidate(A,True)
            if a is not None:settled(min(a,u))
            return
        candidate(A)
        if u<=max(best,required_paid):settled(u);return
        v=next((v for v,k in X.variables if v not in p),None)
        if v is None and variable_order is not None:v=next((v for v in variable_order(p)if v not in p and 0<=v<n),None)
        if v is None:v=next(v for v in range(n)if v not in p)
        for j in range(len(D.options[v])):
            p[v]=j;depth(p,u);del p[v]
    try:
        push({},root_u)
        while Q:
            z,_,a,c=heappop(Q);qrecords-=c;H=-z;current=(a,H)
            if H<=max(best,required_paid):settled(H);current=None;continue
            p=dict(a);u,X=bound(p);u=min(u,H);current=(a,u);stats['boxes']+=1;stats['core_debit_ticks']+=X.conflict_debit;stats['cores']+=len(X.cores)
            if u<=max(best,required_paid):settled(u);current=None;continue
            A=point(p,X.suggested)
            if len(p)==n:
                q=candidate(A,True)
                if q is not None:settled(min(u,q))
                current=None;continue
            # One coherent witness from satisfiable graded-goal subset.
            candidate(A)
            # If its verified lower closes this WHOLE physical box, prune.
            if u<=max(best,required_paid):settled(u);current=None;continue
            v=next((v for v,k in X.variables if v not in p),None)
            if v is None and variable_order is not None:v=next((v for v in variable_order(p)if v not in p and 0<=v<n),None)
            if v is None:v=next(v for v in range(n)if v not in p)
            # Branch actual physical values only; all children inherit safe U.
            # Keep current whole-box U until EVERY child enqueued.
            need=(2+2*(len(p)+1))*len(D.options[v])
            if qrecords+need+len(seen)*(n+1)>records:
                stats['depth_fallbacks']+=1
                for j in range(len(D.options[v])):
                    p[v]=j;depth(p,u);del p[v]
            else:
                for j in range(len(D.options[v])):
                    c=dict(p);c[v]=j;push(c,u)
            current=None
        complete=True
    except (DiagramLimit,Refused,MemoryError,RecursionError,Unresolved):complete=False
    upper=closed
    if Q:upper=max((-Q[0][0]),upper if upper is not None else -Q[0][0])
    if current is not None:upper=max(current[1],upper if upper is not None else current[1])
    if not complete and upper is None:upper=root_u
    if best_score is not None:upper=max(best_score[1],upper if upper is not None else best_score[1])
    return Fit(best_cp,best_A,best_score,upper,complete,dict(stats))


def proper_score(old,answer_probability,bits):
    """Actual conditional stopped/full answer probability enclosure; an
    answer-blind proper positive reserve is mandatory, not a gold-hit score.
    Independent endpoint ratio safe; sharper same-base coupling optional."""
    a,b=(F(old),F(old))if isinstance(old,(int,F))else tuple(map(F,old))
    c,d=(F(answer_probability),F(answer_probability))if isinstance(answer_probability,(int,F))else tuple(map(F,answer_probability))
    if not 0<a<=b<=1 or not 0<c<=d<=1:raise ValueError('proper positive actual answer probability interval')
    return ticks(c/b,bits)[0],ticks(d/a,bits)[1]

@dataclass(frozen=True)
class Value:
    sort:object
    atom:object

@dataclass(frozen=True)
class Signature:
    args:tuple
    result:object

class AnonymousBank:
    """Source-born table cells; no operation logic or internal target labels.
    Exact argument tuple equality determines a globally tied physical row.
    Only tuples reachable on the actual answer-blind finite source graph are
    declared, including alternative operands/earlier effects. A caller-owned
    portable sparse table codec supplies default values outside this extent.
    This is complete for all declared rows, NOT all wider types, graph layouts,
    or code compression of unqueried rows. The actual CP encoder sets prices.
    """
    def __init__(self,D,carriers,signatures,namespace='anonymous'):
        self.D=D;self.ns=namespace
        self.carriers={k:tuple(Value(k,x)for x in v)for k,v in carriers.items()}
        if any(not A or len(set(A))!=len(A)for A in self.carriers.values()):raise ValueError('actual finite anonymous type carrier')
        self.signatures=dict(signatures);self.rows={}
        for k,Q in self.signatures.items():
            if Q.result not in self.carriers or any(t not in self.carriers for t in Q.args):raise ValueError('actual typed operation signature')
        self.nrecords=sum(map(len,self.carriers.values()))+sum(1+len(Q.args)for Q in self.signatures.values())
        D.check(self.nrecords)
    def constant(self,sort,atom):
        z=Value(sort,atom)
        if z not in self.carriers[sort]:raise ValueError('actual typed constant outside carrier')
        return self.D.leaf(z)
    def call(self,op,roots):
        Q=self.signatures[op];D=self.D;roots=tuple(roots)
        if len(roots)!=len(Q.args):raise ValueError('actual operation arity')
        def leaf(A):
            if any(not isinstance(x,Value)or x.sort!=t or x not in self.carriers[t]for x,t in zip(A,Q.args)):raise ValueError('actual typed operation input')
            k=(self.ns,op,A)
            if k not in D.ids:
                D.check(self.nrecords+len(self.rows)*(2+len(Q.args)),len(A)+1,'source-reached anonymous cells')
                D.declare(k,self.carriers[Q.result]);self.rows[k]=(op,A)
            elif k not in self.rows:raise ValueError('actual cell namespace collision')
            return D.read(k)
        return D.lift(roots,leaf)
    def sparse_tables(self,assignment,default):
        """Actual semantic table payloads for caller's codec, NOT a checkpoint.
        default(op)->actual Value in result carrier; the CODEC may choose best
        actual default/reprice all layouts. Unreached cells use this default.
        If source discovery refused, the grammar is restricted to declared
        rows and that default (report scope separately)."""
        C={op:[]for op in self.signatures};Z={op:default(op)for op in C}
        if any(z not in self.carriers[self.signatures[op].result]for op,z in Z.items()):raise ValueError('actual typed default')
        for k,(op,A) in self.rows.items():
            y=assignment[k]
            if y not in self.carriers[self.signatures[op].result]:raise ValueError('actual typed selected cell')
            if y!=Z[op]:C[op].append((A,y))
        return {op:(Z[op],tuple(C[op]))for op in C}

@dataclass(frozen=True)
class AffineFrame:
    """Probability of actual observed answer in a shared learned proper row
    is a_i + b_i*w_g(y_i), with a,b>=0 (e.g. old positive reserve and gate).
    a_hi,b_hi are certified upper endpoints; old_lo is actual positive
    lower endpoint. root is the answer-BLIND result/row identity diagram,
    not score or gold. Unknown root treated as separate free row."""
    root:object
    answer:object
    a_hi:F
    b_hi:F
    old_lo:F
    multiplicity:int=1
    def __post_init__(self):
        for k in ('a_hi','b_hi','old_lo'):object.__setattr__(self,k,F(getattr(self,k)))
        if not 0<self.old_lo<=1 or not 0<=self.a_hi<=1 or not 0<=self.b_hi<=1 or self.a_hi+self.b_hi<=0 or type(self.multiplicity)is not int or self.multiplicity<1:raise ValueError('actual positive affine answer law upper')


def relaxed_row(rows,W=None):
    """Exact concave waterfill of sum_y n_y log((A_y+B_y w_y)/n_y)
    over proper categorical simplex, after Jensen pooling of actual uses.
    No numerical optimization, unknown zero tickets allowed ONLY in upper.
    Returns an exact maximizing rational row on observed answer support."""
    R=[];A={}
    for y,(n,a,b)in rows.items():
        n=int(n);a=F(a);b=F(b)
        if n<1 or min(a,b)<0 or a+b<=0:raise ValueError('actual nonempty affine count rows')
        A[y]=F(0)
        if b:R.append((y,n,a/b))
    if not R:
        A[next(iter(A))]=F(1)
        return A
    if W is not None:W.charge(len(R)*max(1,len(R).bit_length()),kind='free answer row active set')
    # Breakpoint r/n in increasing order: active iff lambda*(r/n)<1.
    R.sort(key=lambda x:x[2]/x[1]);N=0;Q=F(0);k=0
    for j,(y,n,r) in enumerate(R):
        if N and r*N>=n*(1+Q):break
        N+=n;Q+=r;k=j+1
    for y,n,r in R[:k]:A[y]=n*(1+Q)/N-r
    if any(w<0 for w in A.values())or sum(A.values())!=1:raise ValueError('free proper row waterfill')
    return A

class FreeReadoutUpper:
    """Program search before terminal answer rows fit. If two actual
    frame-root functions are equal under the parameter box, the same row
    MUST serve them. Allow separate unrestricted rows for all other classes
    (may actually merge); no penalty assumption. Jensen handles heterogeneous
    old reserve/gate. Exact raw upper, independent of actual ticket format.
    Works only if root captures EVERY decoded row-selection feature, and
    weights w_g are shared same proper law. Not for independently redrawn
    hidden outcomes or varying readout not represented in root.
    """
    def __init__(self,D,frames,bits,records,cofactor=True):
        self.D=D;self.frames=tuple(frames);self.bits=bits;self.cap=records;self.cofactor=bool(cofactor)
        if type(bits)is not int or bits<2:raise ValueError('directed answer score precision')
        self.old=sum(f.multiplicity*ticks(1/f.old_lo,bits)[1]for f in self.frames)
    def __call__(self,p):
        D=self.D;groups={};r_count=0;memo={};unknown=False
        # Try canonical shared cofactor only if it fits. If refused, retain
        # equality of original root IDs; no false new quotient.
        roots=[]
        if self.cofactor:
            try:
                for f in self.frames:roots.append(None if f.root is None else D.restrict(f.root,p,memo))
            except (DiagramLimit,Refused,MemoryError,RecursionError):roots=[]
        if not roots:roots=[f.root for f in self.frames]
        for i,(f,r) in enumerate(zip(self.frames,roots)):
            k=(0,i)if r is None else(1,r)
            R=groups.setdefault(k,{})
            if f.answer not in R:
                r_count+=1
                if r_count+len(groups)+len(roots)+len(memo)>self.cap:raise DiagramLimit('unrestricted answer readout upper records')
                R[f.answer]=[0,F(0),F(0)]
            q=R[f.answer];m=f.multiplicity;q[0]+=m;q[1]+=m*f.a_hi;q[2]+=m*f.b_hi
            D.check(r_count+len(groups)+len(roots)+len(memo),1,'same-row answer quotient')
        H=self.old
        for R in groups.values():
            w=relaxed_row(R,D.W)
            for y,(n,a,b)in R.items():
                q=(a+b*w[y])/n
                if q<=0:raise ValueError('actual positive answer upper')
                H+=n*ticks(q,self.bits)[1]
        return min(self.old,H)
