"""Source-only optional exact cost routes for dynamic definition unions.

FastContextPrice: exact same context tariff without reconstructing any
candidate model, when actual index fields have invariant width.
GuardBudget: drop positive guards proved impossible inside a declared
physical CP domain; does NOT create an unbounded exact response chart.
Ordinary full positive closure remains exact semantic fallback.
"""
from collections import Counter
from dynamic_clause_memory import Clause,Goal
from dynamic_clause_union import DefinitionFamily,expr_remap,sizeblob
from learned_span_operations import Operation
from causal_native_package import u
from joint_latent_parse import Refused as ParseRefused
from latent_static_rule_fee import nonneutral_head_min


def bits(m):
    while m:
        z=m&-m;yield z.bit_length()-1;m^=z


class FastContextPrice:
    """All actual reference widths invariant under op deletion. For
    the certified uniform paired-context cover, every selected dynamic
    definition's encoded payload and every transitive op's byte length
    is unchanged by index compaction; count/header/pointer fields still
    use actual integer lengths.
    """
    def __init__(self,F):
        if not isinstance(F,DefinitionFamily)or not F.monotone:
            raise ParseRefused('no certified uniform context price route')
        n=len(F.base.span.ops)
        if n and len(u(8*(n-1)+3))!=1:
            raise ParseRefused('operation index widths change under compaction')
        self.F=F;self.routes=tuple(len(u(j))+len(u(t))for j,t in F.routes)
        self.classes=sizeblob(F.classes_bytes);self.op=tuple(len(z.wire())for z in F.base.span.ops)
        N=len(F.base_cons)-1;T=[]
        for i,x in F.defs:
            S=()if i==N else F.base.P.sigs[i]
            T.append((i,isinstance(x,Clause),len(x.wire(S))))
        self.defs=tuple(T);self.ops=tuple(sum(1<<i for i in O)for O in F.ops)
        self.static=N
    def __call__(self,I):
        I=tuple(sorted(set(I)));k=0;m=0;C={};a=0
        for i in I:
            self.F.L.charge();p,r,n=self.defs[i];a+=n;m|=self.ops[i]
            if p!=self.static:k|=1<<p
            z=C.get(p,(0,0));C[p]=(z[0]+int(r),z[1]+int(not r))
        K=k.bit_count();O=m.bit_count()
        storage=1+len(u(K))+sum(self.routes[i]for i in bits(k))
        span=0 if not m else 5+len(u(O))+sum(self.op[i]for i in bits(m))
        # Static constructor count fields even when no selected static
        # definitions; all dynamic entries have one compact ID.
        c,g=C.get(self.static,(0,0));n=5+storage+sizeblob(span)+self.classes+len(u(K))+len(u(2*c))+len(u(g))+a
        for r,i in enumerate(bits(k)):
            c,g=C[i];n+=len(u(r))+len(u(2*c))+len(u(g))
        return n


def fast_price(F):
    """Exact optional price route; caller retains F's existing source
    body_size as fallback. No tests/data, no numerical prediction."""
    try:A=FastContextPrice(F)
    except ParseRefused:return False
    F.body_size=A;return True


class GuardBudget:
    """Optional bounded-chart closure hook.

    body_cap is a CERTIFIED upper on the full DCL1 byte length of EVERY
    active decoded candidate admitted by the actual outer CP cap. It is
    NOT inferred from arbitrary user data, guessed compression rate,
    or an individual definition cost. Owner must bind the resulting
    chart to this physical admitted domain (all bigger candidates
    separately excluded by raw ceiling or explicitly outside scope).

    For each MDD node prove min_{selected satisfying path} additive
    physical lower > cap. Such a guard is false in all admitted masks.
    Min path runs on actual positive guard BDD with one physical bit
    per definition. Outside-domain assignments may be changed by this
    chart; direct decoded replay is authority for accepted CP.
    """
    def __init__(self,F,answers,query_sets,physical,absolute_lower,*,body_cap=None,domain_certificate,delegate=None):
        if not isinstance(F,DefinitionFamily)or type(physical)is not int or physical<0 or domain_certificate is not True:
            raise ValueError('actual monotone whole-CP byte lower certificate')
        self.answers=tuple(answers);self.queries=tuple(tuple(q)for q in query_sets);self.physical=physical
        self.absolute_lower=absolute_lower
        if not self.queries or any(not F.ids(q)for q in self.queries):raise ValueError('actual active query domain')
        h=min(nonneutral_head_min(tuple(F.observers[i]for i in q),len(self.answers))for q in self.queries)
        # Actual embedding is monotone in both component sizes. Find
        # its largest possibly affordable FULL DCL body size. Refuse
        # the optional route if this elementary finite bracket fails.
        if body_cap is None:
            a=3;b=physical+5
            if absolute_lower(b,h)<=physical:raise ParseRefused('no finite admitted full-body bracket')
            while b-a>1:
                F.L.charge();m=(a+b)//2
                if absolute_lower(m,h)<=physical:a=m
                else:b=m
            body_cap=a
        if type(body_cap)is not int or body_cap<3 or absolute_lower(body_cap+1,h)<=physical:
            raise ValueError('actual full-body cap for every admitted physical CP')
        self.F=F;self.cap=body_cap;self.delegate=delegate;self.stats=Counter()
        # All current physical DCL direct-list fields; loosen if an
        # arbitrary nonuniform storage projection changes term code.
        base=11+sizeblob(F.classes_bytes)
        cost=tuple(F.cost)
        if F.monotone:
            # Actual minimal definition fields after lowering every
            # compact op index; base storage columns all retained.
            from dynamic_clause_family import rewrite_constructor
            from dynamic_clause_memory import Constructor
            J={j:0 for j in range(len(F.base.span.ops))};P=F.base.P;D=[]
            for i,x in F.defs:
                C=Constructor((x,),())if isinstance(x,Clause)else Constructor((),(x,))
                z=rewrite_constructor(C,lambda j:j,J);S=()if i==len(F.base_cons)-1 else P.sigs[i]
                D.append(len((z.clauses+z.goals)[0].wire(S)))
            cost=tuple(D)
        # Fractional once-only shared definition attribution, directed
        # down to a common integer unit. Each physical op/base route
        # cost is allocated over ALL its potential selecting users, so
        # any actual subset pays at most the true once-charged cost.
        scale=max(1,len(F.defs));w=[c*scale for c in cost]
        for p in sorted({i for i,x in F.defs if i<len(F.base_cons)-1}):
            J=tuple(i for i,(q,x)in enumerate(F.defs)if p==q)
            c=3 # current mandatory nonempty constructor entry fields
            if F.monotone:c+=sum(len(u(x))for x in F.routes[p])
            t=c*scale//len(J)
            for i in J:w[i]+=t
        if F.monotone:
            # STB1 no transform routes; each dependency retained by
            # every selected user, actual minimal nested index wire.
            J={j:0 for j in range(len(F.base.span.ops))}
            for j,o in enumerate(F.base.span.ops):
                I=tuple(i for i,P in enumerate(F.ops)if j in P)
                if not I:continue
                c=len(Operation(o.arity,expr_remap(o.expr,J)).wire());t=c*scale//len(I)
                for i in I:w[i]+=t
        self.scale=scale;self.W=tuple(w);self.limit=(body_cap-base)*scale
        # If body cap below even fixed mandatory header, no active
        # candidates; caller may avoid any compilation entirely.
        self.limit=max(-1,self.limit)
    def validate_driver(self,D,Q):
        if D.S.pool.family is not self.F or D.F is not self.F or D.physical!=self.physical or D.answers!=self.answers or D.absolute_lower is not self.absolute_lower or not set(Q)<=set(self.queries):
            raise ValueError('budgeted response chart cannot escape actual complete physical domain')
    def __call__(self,F,pool,C,Q,B):
        if F is not self.F or pool.family is not F:raise ValueError('actual same budgeted family/source chart')
        owner=getattr(pool,'union_cost_scope',None)
        if owner is not None and owner is not self:raise ValueError('actual one fixed physical scope per response chart')
        pool.union_cost_scope=self
        # Do not alter original guard variables or keeper schema. Every
        # removed cofactor is universally impossible at this fixed
        # physical admitted domain. If native delegate doesn't use B.mk
        # it may construct full guards instead, still a correct route.
        D=B.D;W=self.W;cap=self.limit
        inf=max(0,cap+1);M={B.zero:inf,B.one:0};old=B.mk
        def cost(r):
            if r in M:return M[r]
            B.L.charge();b=D.A[r]
            if b is None:raise ValueError('actual Boolean guard terminal')
            q=min(inf,cost(b.ch[0]),W[b.v]+cost(b.ch[1]))
            B.A.add(2);M[r]=q;return q
        def mk(v,ch):
            ch=tuple(ch);B.L.charge()
            q=min(inf,cost(ch[0]),W[v]+cost(ch[1]))
            if q>cap:
                self.stats['guards_excluded']+=1;return B.zero
            r=old(v,ch)
            if r not in M:B.A.add(2);M[r]=q
            return r
        B.mk=mk
        self.stats['frames']+=1
        if self.delegate is not None:return self.delegate(F,pool,C,Q,B)
        return None # existing guarded closure uses exact same local B

