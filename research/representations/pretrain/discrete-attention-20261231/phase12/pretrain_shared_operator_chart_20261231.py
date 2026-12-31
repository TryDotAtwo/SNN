"""Exact shared-operator candidate chart for raw-derived infix expressions.
Learner supplies operand/token/bracket parse, native pure exact ops, candidate
global mapping and precedence. No GSM8K fitting or hard-coded markers here.
Uniform weighting of complete admissible parse trees is an explicit model;
custom policy requires certified local cache dependency key.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,OrderedDict
from itertools import product
from math import prod
import pretrain_arithmetic_observer_20261231 as A

@dataclass(frozen=True,eq=False)
class Expr:
    values:tuple
    tokens:tuple
    groups:tuple=() # required laminar operand spans [i,j), raw parser output
    def __post_init__(self):
        n=len(self.values);assert n and len(self.tokens)==n-1
        assert all(isinstance(v,(int,F,bool)) for v in self.values)
        for i,j in self.groups:assert 0<=i<j<=n
        for i,j in self.groups:
            for a,b in self.groups:
                assert j<=a or b<=i or (i<=a and b<=j) or (a<=i and j<=b)
    def identity(self):return (tuple(A.typed(v) for v in self.values),self.tokens,self.groups)
    def __hash__(self):return hash(self.identity())
    def __eq__(self,x):return isinstance(x,Expr) and self.identity()==x.identity()

@dataclass(frozen=True)
class Operator:
    fn:object # pure exact callable on native tuple, None domain fail
    terms:object=None # optional verified rational polynomial semantics

@dataclass
class Config:
    op:dict # every raw token -> operator ID
    rank:dict # raw token -> actual precedence (larger tighter)
    assoc:dict # L/R/A (all tied splits admissible) per token

class InfixPolicy:
    # Structural required groups and relative precedence. Explicit semantics
    # for mixed associativity: minimal root split allowed iff A or L at
    # rightmost minimum or R at leftmost; none means no admissible parse.
    # This is a declared grammar, not universal conventional precedence.
    def valid(self,E,i,j):
        return all(j<=a or b<=i or (i<=a and b<=j) or (a<=i and j<=b) for a,b in E.groups)
    def splits(self,E,i,j,C):
        possible=[k for k in range(i+1,j) if self.valid(E,i,k) and self.valid(E,k,j)
                  and not any(i<=a<k<b<=j and (a,b)!=(i,j) for a,b in E.groups)]
        if not possible:return ()
        low=min(C.rank[E.tokens[k-1]] for k in possible)
        roots=[k for k in possible if C.rank[E.tokens[k-1]]==low]
        return tuple((k,F(1)) for k in roots if C.assoc[E.tokens[k-1]]=='A'
                     or (C.assoc[E.tokens[k-1]]=='L' and k==roots[-1])
                     or (C.assoc[E.tokens[k-1]]=='R' and k==roots[0]))
    def scope_key(self,tokens,C):
        ts=sorted(set(tokens),key=lambda t:(type(t).__name__,repr(t)))
        rr={v:k for k,v in enumerate(sorted(set(C.rank[t] for t in ts)))}
        return tuple((t,C.op[t],rr[C.rank[t]],C.assoc[t]) for t in ts)
    def key(self,E,i,j,C):
        # Scope restriction only; actual sequence/groups fixed in Chart.
        return self.scope_key(E.tokens[i:j-1],C)

class Limit(Exception):pass

class SharedCache:
    """Optional cross-expression exact semantic cache for same native library
    and default local infix policy. Cap counts exact cell records, not bytes.
    Eviction only discards reusable work; never changes semantics.
    """
    def __init__(self,ops,cap=None):
        assert cap is None or cap>=0
        self.ops=dict(ops);self.cap=cap;self.memo=OrderedDict();self.evictions=0
    def get(self,k):
        if k not in self.memo:return None
        x=self.memo[k];self.memo.move_to_end(k);return x
    def put(self,k,v):
        self.memo[k]=v;self.memo.move_to_end(k)
        if self.cap is not None and len(self.memo)>self.cap:
            self.memo.popitem(last=False);self.evictions+=1

class Chart:
    def __init__(self,E,ops,policy=None,shared=None):
        self.E=E;self.ops=dict(ops);self.policy=policy or InfixPolicy()
        self.memo={};self.computed=0;self.hits=0;self.work=0;self.shared=shared
        if shared is not None:assert type(self.policy) is InfixPolicy and shared.ops==self.ops
    def shared_key(self,i,j,C):
        ts=self.E.tokens[i:j-1];rr={v:k for k,v in enumerate(sorted(set(C.rank[t] for t in ts)))}
        return (tuple(A.typed(v) for v in self.E.values[i:j]),
                tuple((C.op[t],rr[C.rank[t]],C.assoc[t]) for t in ts),
                tuple(sorted((a-i,b-i) for a,b in self.E.groups if i<=a and b<=j)))
    def keyof(self,i,j,C):
        return (i,j,self.policy.key(self.E,i,j,C))
    def leaf(self,i):return {A.typed(self.E.values[i]):F(1)}
    def apply(self,op,x,y):
        if x[0]=='fail' or y[0]=='fail':return ('fail',None)
        d=self.ops[op]
        if d.terms is not None and (x[0]!='rat' or y[0]!='rat'):return ('fail',None)
        return A.typed(d.fn((x[1],y[1])))
    def _cell(self,i,j,C,deadline):
        key=self.keyof(i,j,C)
        if key in self.memo:self.hits+=1;return self.memo[key]
        sk=None
        if self.shared is not None:
            sk=self.shared_key(i,j,C);v=self.shared.get(sk)
            if v is not None:self.hits+=1;self.memo[key]=v;return v
        if j==i+1:out=self.leaf(i)
        else:
            out=defaultdict(F)
            for k,w in self.policy.splits(self.E,i,j,C):
                assert isinstance(w,(int,F)) and w>=0 and i<k<j
                if not w:continue
                left=self._cell(i,k,C,deadline);right=self._cell(k,j,C,deadline)
                op=C.op[self.E.tokens[k-1]]
                for x,a in left.items():
                    for y,b in right.items():
                        if deadline is not None and self.work>=deadline:raise Limit
                        self.work+=1
                        out[self.apply(op,x,y)]+=F(w)*a*b
            out=dict(out)
        # No incomplete cell is memoized. All candidates use shared θ at
        # every occurrence; cache only complete exact restricted semantics.
        self.memo[key]=out;self.computed+=1
        if self.shared is not None:self.shared.put(sk,out)
        return out
    def values(self,C,tuple_cap=None):
        assert tuple_cap is None or tuple_cap>=0
        old=(self.work,self.computed,self.hits)
        try:d=self._cell(0,len(self.E.values),C,None if tuple_cap is None else self.work+tuple_cap)
        except Limit:return None,{'complete':False,'tuple_products':self.work-old[0],'cells_computed':self.computed-old[1],'cells_reused':self.hits-old[2]}
        return d,{'complete':True,'tuple_products':self.work-old[0],'cells_computed':self.computed-old[1],
                  'cells_reused':self.hits-old[2],'root_distinct_values':len(d)}
    def score_full(self,C,y,complete,P0,g,codec=A.RationalCodec(),bool_surfaces=None,tuple_cap=None):
        d,m=self.values(C,tuple_cap)
        return ratio_of_distribution(d,y,complete,P0,g,codec,bool_surfaces),m
    def forest(self,C):
        # Explicit reachable acyclic parse forest for modular/hybrid target
        # observer when full semantic chart not justified. Fixed global C.
        seen=set();stack=[(0,len(self.E.values))]
        while stack:
            i,j=stack.pop()
            if (i,j) in seen:continue
            seen.add((i,j))
            if j>i+1:
                for k,w in self.policy.splits(self.E,i,j,C):
                    if w:stack.extend(((i,k),(k,j)))
        spans=sorted(seen,key=lambda z:(z[1]-z[0],z));idx={s:i for i,s in enumerate(spans)};G=[]
        for i,j in spans:
            if j==i+1:
                v=self.E.values[i]
                if isinstance(v,bool):es=[A.NativeRule(F(1),(),fn=lambda xs,v=v:v)]
                else:es=[A.NativeRule(F(1),(),((F(v),()),))]
            else:
                es=[]
                for k,w in self.policy.splits(self.E,i,j,C):
                    if not w:continue
                    op=self.ops[C.op[self.E.tokens[k-1]]];ch=(idx[i,k],idx[k,j])
                    if op.terms is not None:es.append(A.NativeRule(F(w),ch,tuple(op.terms),ops=1))
                    else:es.append(A.NativeRule(F(w),ch,fn=op.fn,ops=1))
            G.append(tuple(es))
        return G
    def estimate(self,C):
        # Upper on missing cell Cartesian tuple products from structural
        # derivation counts, exact cache table widths tighten. Counts
        # arithmetic/storage/preprocessing outside scalar ledger.
        seen={};total=0
        def rec(i,j):
            nonlocal total
            key=self.keyof(i,j,C)
            if key in seen:return seen[key]
            if key in self.memo:n=len(self.memo[key])
            elif j==i+1:n=1
            else:
                n=0
                for k,w in self.policy.splits(self.E,i,j,C):
                    if w:
                        v=rec(i,k)*rec(k,j);n+=v;total+=v
            seen[key]=n;return n
        n=rec(0,len(self.E.values));return total,n
    def score(self,C,y,complete,P0,g,codec=A.RationalCodec(),bool_surfaces=None,tuple_budget=None,exact_native_cap=None):
        if tuple_budget is None:
            return self.score_full(C,y,complete,P0,g,codec,bool_surfaces)
        b,n=self.estimate(C)
        if b<=tuple_budget:
            d,m=self.score_full(C,y,complete,P0,g,codec,bool_surfaces,tuple_budget);m['backend']='full-chart';return d,m
        # Observer backend for a single requested output. Exact nonpoly
        # closure cap separate; full semantic chart remains general fallback.
        native_budget=tuple_budget if exact_native_cap is None else min(tuple_budget,exact_native_cap)
        h=A.Hybrid(self.forest(C),maxops=0,exact_tuple_cap=native_budget)
        remain=max(0,tuple_budget-h.work)
        v,m=h.score(y,complete,P0,g,codec,bool_surfaces,wanted=0,tuple_budget=remain)
        m['backend']='hybrid-observer';m['full_chart_tuple_bound']=b;return v,m

def ratio_of_distribution(d,y,complete,P0,g,codec=A.RationalCodec(),bool_surfaces=None):
    assert 0<P0<=1 and 0<=g<=1;P0=F(P0);g=F(g)
    if d is None:return (1-g,1-g+g/P0) # sound unknown specialist mass
    Z=sum(d.values())
    if not Z or not g:return (F(1),F(1))
    fallback=F(0);hit=F(0)
    for (t,v),w in d.items():
        if t=='rat':raw=codec.render(v.numerator,v.denominator)
        elif t=='bool' and bool_surfaces is not None:raw=bool_surfaces[int(v)]
        else:fallback+=w;continue
        if raw==y if complete else raw.startswith(y):hit+=w
    x=1-g+g*(fallback*P0+hit)/(Z*P0);return x,x

def make_replacement(C,token,op=None,rank=None,assoc=None):
    a=dict(C.op);b=dict(C.rank);c=dict(C.assoc)
    if op is not None:a[token]=op
    if rank is not None:b[token]=rank
    if assoc is not None:c[token]=assoc
    return Config(a,b,c)

def brute(E,C,ops,policy=None):
    # independent literal parse enumeration, small controls only.
    p=policy or InfixPolicy()
    def rec(i,j):
        if j==i+1:return [(A.typed(E.values[i]),F(1))]
        out=[]
        for k,w in p.splits(E,i,j,C):
            for (x,a),(y,b) in product(rec(i,k),rec(k,j)):
                d=ops[C.op[E.tokens[k-1]]]
                z=('fail',None) if x[0]=='fail' or y[0]=='fail' or (d.terms is not None and (x[0]!='rat' or y[0]!='rat')) else A.typed(d.fn((x[1],y[1])))
                out.append((z,w*a*b))
        return out
    g=defaultdict(F)
    for v,w in rec(0,len(E.values)):g[v]+=w
    return dict(g)

def controls():
    ops={'add':Operator(lambda x:x[0]+x[1],((F(1),(1,0)),(F(1),(0,1)))),
         'sub':Operator(lambda x:x[0]-x[1],((F(1),(1,0)),(F(-1),(0,1)))),
         'mul':Operator(lambda x:x[0]*x[1],((F(1),(1,1)),)),
         'div':Operator(lambda x:None if not x[1] else x[0]/x[1])}
    tests=0;reuse=0;fresh=0;observer=0
    for groups in ((),((1,4),),((0,2),(2,4))):
        E=Expr((F(1),F(2),F(3),F(0)),(b'a',b'b',b'a'),groups)
        C=Config({b'a':'add',b'b':'mul'},{b'a':0,b'b':1},{b'a':'A',b'b':'A'})
        configs=[C,Config(dict(C.op),{b'a':4,b'b':10},dict(C.assoc))]
        for t in (b'a',b'b'):
            for op in ops:configs.append(make_replacement(C,t,op=op))
            for rank in (0,1):configs.append(make_replacement(C,t,rank=rank))
            for assoc in ('L','R','A'):configs.append(make_replacement(C,t,assoc=assoc))
        H=Chart(E,ops)
        for x in configs:
            d,m=H.values(x);truth=brute(E,x,ops);assert d==truth
            Q=Chart(E,ops);_,z=Q.values(x);fresh+=z['cells_computed'];reuse+=m['cells_computed'];tests+=1
            y=b'3\n';v=ratio_of_distribution(truth,y,True,F(1,5),F(1,4))
            g=A.Hybrid(H.forest(x),maxops=0);a,_=g.score(y,True,F(1,5),F(1,4),wanted=0)
            assert a==v;observer+=1
    E=Expr((F(1),F(2),F(3)),(b'a',b'b'))
    C=Config({b'a':'add',b'b':'mul'},{b'a':0,b'b':1},{b'a':'L',b'b':'L'})
    assert Chart(E,ops).values(C)[0]=={('rat',F(7)):F(1)}
    assert Chart(Expr(E.values,E.tokens,((0,2),)),ops).values(C)[0]=={('rat',F(9)):F(1)}
    S=SharedCache(ops)
    D=Chart(E,ops,shared=S);v,m=D.values(C)
    E2=Expr(E.values,(b'x',b'y'));C2=Config({b'x':'add',b'y':'mul'},{b'x':2,b'y':9},{b'x':'L',b'y':'L'})
    v2,m2=Chart(E2,ops,shared=S).values(C2)
    assert v==v2 and m2['cells_computed']==0
    return {'shared_mapping_cases':tests,'hybrid_observer_cases':observer,
            'fresh_cells':fresh,'shared_cells_computed':reuse}

@dataclass(frozen=True)
class Observation:
    expr:Expr
    target:bytes
    complete:bool
    P0:F # proper frozen base segment/prefix probability
    gate:F
    codec:object=A.RationalCodec()
    bool_surfaces:object=None
    multiplicity:int=1
    def __post_init__(self):
        assert isinstance(self.P0,(F,int)) and 0<self.P0<=1
        assert isinstance(self.gate,(F,int)) and 0<=self.gate<=1
        assert isinstance(self.multiplicity,int) and self.multiplicity>=1

def balanced_product(values):
    a=list(values)
    if not a:return F(1)
    while len(a)>1:a=[a[i]*a[i+1] if i+1<len(a) else a[i] for i in range(0,len(a),2)]
    return a[0]

class CorpusOracle:
    """Caller must provide pure observed-prefix segment factors whose proper
    raw likelihood product matches full model. Hidden prior writer state
    depending on theta is outside this local-scope contract.
    """
    def __init__(self,observations,ops,shared_cap=None,share_cross=True):
        self.by_expr=defaultdict(list);self.charts={};self.ops=dict(ops)
        self.shared=SharedCache(ops,shared_cap) if share_cross else None
        self.factor_cache={};self.scope_expr=defaultdict(list)
        for o in observations:self.by_expr[o.expr].append(o)
        for e in self.by_expr:
            self.charts[e]=Chart(e,ops,shared=self.shared)
            self.scope_expr[frozenset(e.tokens)].append(e)
    def expr_key(self,e,C):
        h=self.charts[e];return h.keyof(0,len(e.values),C)
    def expr_factor(self,e,C,tuple_cap=None):
        key=(e,self.expr_key(e,C))
        if key in self.factor_cache:return self.factor_cache[key],{'factor_reused':True,'tuple_products':0,'cells_computed':0}
        h=self.charts[e];d,m=h.values(C,tuple_cap)
        lo=[];hi=[]
        for o in self.by_expr[e]:
            a,b=ratio_of_distribution(d,o.target,o.complete,o.P0,o.gate,o.codec,o.bool_surfaces)
            lo.append(a**o.multiplicity);hi.append(b**o.multiplicity)
        result=(balanced_product(lo),balanced_product(hi))
        if m['complete']:self.factor_cache[key]=result
        m['factor_reused']=False
        return result,m
    def scope_factor(self,scope,C,tuple_budget=None):
        # Exact/interval factor for caller's global max-product solver.
        lo=[];hi=[];work=0;cells=0;reused=0
        for e in self.scope_expr[scope]:
            cap=None if tuple_budget is None else max(0,tuple_budget-work)
            (a,b),m=self.expr_factor(e,C,cap);lo.append(a);hi.append(b)
            work+=m.get('tuple_products',0);cells+=m.get('cells_computed',0);reused+=bool(m.get('factor_reused'))
        return (balanced_product(lo),balanced_product(hi)),{'tuple_products':work,'cells_computed':cells,'factors_reused':reused}
    def evaluate_many(self,configs,tuple_budget=None,code_bits=None):
        # All global candidate models, no independent local choice. Reuse
        # exact expression factors by actual local restricted semantics.
        # If budget exhausted, unresolved factors contribute sound bounds.
        cs=list(configs)
        assert code_bits is None or (len(code_bits)==len(cs) and all(isinstance(x,int) and x>=0 for x in code_bits))
        lo=[[] for _ in cs];hi=[[] for _ in cs];work=cells=reuse=0
        keys=0
        for e in self.by_expr:
            groups=defaultdict(list)
            for i,C in enumerate(cs):groups[self.expr_key(e,C)].append(i)
            keys+=len(groups)
            for ids in groups.values():
                cap=None if tuple_budget is None else max(0,tuple_budget-work)
                (a,b),m=self.expr_factor(e,cs[ids[0]],cap)
                work+=m.get('tuple_products',0);cells+=m.get('cells_computed',0);reuse+=bool(m.get('factor_reused'))
                for i in ids:lo[i].append(a);hi[i].append(b)
        ans=[]
        for i in range(len(cs)):
            a=balanced_product(lo[i]);b=balanced_product(hi[i])
            if code_bits is not None:
                C=1<<code_bits[i];a/=C;b/=C
            ans.append((a,b))
        return ans,{'global_candidates':len(cs),'unique_expressions':len(self.by_expr),
                     'local_factor_groups':keys,'tuple_products':work,'cells_computed':cells,'factors_reused':reuse,
                     'shared_cache_records':len(self.shared.memo) if self.shared else 0}
    def exact_delta(self,base,C):
        # Changed local factor ratio only; all unchanged raw usages cancel.
        numerator=[];denominator=[];changed=0
        for e in self.by_expr:
            if self.expr_key(e,base)==self.expr_key(e,C):continue
            a,_=self.expr_factor(e,base);b,_=self.expr_factor(e,C)
            assert a[0]==a[1] and b[0]==b[1] and a[0]>0
            denominator.append(a[0]);numerator.append(b[0]);changed+=1
        return balanced_product(numerator)/balanced_product(denominator),changed

def corpus_controls():
    ops={'add':Operator(lambda x:x[0]+x[1]),'sub':Operator(lambda x:x[0]-x[1]),
         'mul':Operator(lambda x:x[0]*x[1])}
    C=Config({b'a':'add',b'b':'mul'},{b'a':0,b'b':1},{b'a':'A',b'b':'A'})
    K=[C,make_replacement(C,b'a',op='sub'),make_replacement(C,b'b',rank=-1)]
    E1=Expr((F(1),F(2),F(3)),(b'a',b'b'))
    E2=Expr((F(2),F(3)),(b'b',))
    obs=[Observation(E1,b'7\n',True,F(1,10),F(1,4),multiplicity=2),
         Observation(E1,b'9\n',True,F(1,8),F(1,4)),
         Observation(E2,b'6\n',True,F(1,20),F(1,2))]
    O=CorpusOracle(obs,ops);z,m=O.evaluate_many(K)
    for c,v in zip(K,z):
        x=F(1)
        for o in obs:
            d=brute(o.expr,c,ops);r=ratio_of_distribution(d,o.target,o.complete,o.P0,o.gate)[0]
            x*=r**o.multiplicity
        assert v==(x,x)
    a,n=O.exact_delta(K[0],K[1]);assert a==z[1][0]/z[0][0] and n==1
    assert Expr((True,),())!=Expr((F(1),),())
    return {'corpus_candidate_factors':len(z),'local_factor_groups':m['local_factor_groups'],'changed_exprs':n}

class SemanticArena:
    """Intern the ACTUAL weighted execution DAG, not candidate labels.
    Independent child slots ordered; duplicate alternatives with same op
    and child IDs merge by adding weights. No unproved commutativity.
    """
    def __init__(self,ops,record_cap=None):
        self.ops=dict(ops);self.nodes=[];self.index={};self.values_cache=OrderedDict()
        self.cap=record_cap;assert self.cap is None or self.cap>=0
        self.work=0;self.semantic_computed=0;self.semantic_reused=0
    def leaf(self,value):
        x=('leaf',A.typed(value))
        return self.intern(x)
    def intern(self,key):
        if key not in self.index:self.index[key]=len(self.nodes);self.nodes.append(key)
        return self.index[key]
    def branch(self,productions):
        # Each production (operator id,left,right,weight).
        mass=defaultdict(F)
        for op,l,r,w in productions:
            assert 0<=l<len(self.nodes) and 0<=r<len(self.nodes) and isinstance(w,(int,F)) and w>=0
            if w:mass[op,l,r]+=F(w)
        p=tuple((op,l,r,w) for (op,l,r),w in sorted(mass.items(),key=lambda x:(repr(x[0][0]),x[0][1],x[0][2])))
        return self.intern(('branch',p))
    def _eval(self,i,limit):
        if i in self.values_cache:
            self.semantic_reused+=1;self.values_cache.move_to_end(i);return self.values_cache[i]
        kind,data=self.nodes[i]
        if kind=='leaf':out={data:F(1)}
        else:
            out=defaultdict(F)
            for op,l,r,w in data:
                X=self._eval(l,limit);Y=self._eval(r,limit);d=self.ops[op]
                for x,a in X.items():
                    for y,b in Y.items():
                        if limit is not None and self.work>=limit:raise Limit
                        self.work+=1
                        z=('fail',None) if x[0]=='fail' or y[0]=='fail' or (d.terms is not None and (x[0]!='rat' or y[0]!='rat')) else A.typed(d.fn((x[1],y[1])))
                        out[z]+=w*a*b
            out=dict(out)
        self.semantic_computed+=1
        self.values_cache[i]=out;self.values_cache.move_to_end(i)
        if self.cap is not None and len(self.values_cache)>self.cap:self.values_cache.popitem(last=False)
        return out
    def values(self,i,tuple_cap=None):
        pre=(self.work,self.semantic_computed,self.semantic_reused)
        try:x=self._eval(i,None if tuple_cap is None else self.work+tuple_cap);complete=True
        except Limit:x=None;complete=False
        return x,{'complete':complete,'tuple_products':self.work-pre[0],
                  'semantic_nodes_computed':self.semantic_computed-pre[1],
                  'semantic_nodes_reused':self.semantic_reused-pre[2]}
    def forest(self,root):
        need=set();todo=[root]
        while todo:
            i=todo.pop()
            if i in need:continue
            need.add(i);kind,data=self.nodes[i]
            if kind=='branch':todo.extend(j for op,l,r,w in data for j in (l,r))
        order=sorted(need);ids={i:j for j,i in enumerate(order)};G=[]
        for i in order:
            kind,data=self.nodes[i]
            if kind=='leaf':
                t,v=data
                es=[A.NativeRule(F(1),(),((v,()),))] if t=='rat' else [A.NativeRule(F(1),(),fn=lambda xs,v=v:v)]
            else:
                es=[]
                for op,l,r,w in data:
                    d=self.ops[op];ch=(ids[l],ids[r])
                    es.append(A.NativeRule(w,ch,tuple(d.terms),ops=1) if d.terms is not None else A.NativeRule(w,ch,fn=d.fn,ops=1))
            G.append(tuple(es))
        return G

class SyntaxBuilder:
    def __init__(self,E,arena,policy=None):
        self.E=E;self.arena=arena;self.policy=policy or InfixPolicy();self.memo={};self.reuse=0;self.computed=0
    def _node(self,i,j,C):
        key=(i,j,self.policy.key(self.E,i,j,C)) if hasattr(self.policy,'key') else None
        if key is not None and key in self.memo:self.reuse+=1;return self.memo[key]
        if j==i+1:v=self.arena.leaf(self.E.values[i])
        else:v=self.arena.branch((C.op[self.E.tokens[k-1]],self._node(i,k,C),self._node(k,j,C),w)
                                  for k,w in self.policy.splits(self.E,i,j,C) if w)
        if key is not None:self.memo[key]=v
        self.computed+=1;return v
    def root(self,C):return self._node(0,len(self.E.values),C)

class ArenaCorpus:
    """Alternative exact backend: build interned execution topology for
    restricted candidate assignments, then share semantic arithmetic
    globally. Compare full structure+semantic/cache cost to direct chart.
    """
    def __init__(self,observations,ops,record_cap=None):
        self.by_expr=defaultdict(list);self.arena=SemanticArena(ops,record_cap);self.builders={};self.factor_cache={}
        for o in observations:self.by_expr[o.expr].append(o)
        for e in self.by_expr:self.builders[e]=SyntaxBuilder(e,self.arena)
    def factor(self,e,i,cap=None):
        key=(e,i)
        if key in self.factor_cache:return self.factor_cache[key],{'tuple_products':0,'semantic_nodes_computed':0,'factor_reused':True}
        d,m=self.arena.values(i,cap);lo=[];hi=[]
        for o in self.by_expr[e]:
            a,b=ratio_of_distribution(d,o.target,o.complete,o.P0,o.gate,o.codec,o.bool_surfaces)
            lo.append(a**o.multiplicity);hi.append(b**o.multiplicity)
        z=(balanced_product(lo),balanced_product(hi))
        if m['complete']:self.factor_cache[key]=z
        m['factor_reused']=False;return z,m
    def evaluate_many(self,configs,tuple_budget=None,code_bits=None):
        cs=list(configs);assert code_bits is None or (len(code_bits)==len(cs) and all(isinstance(v,int) and v>=0 for v in code_bits))
        lo=[[] for _ in cs];hi=[[] for _ in cs];work=nsem=reused=localgroups=forestgroups=0
        for e,b in self.builders.items():
            groups=defaultdict(list)
            for i,C in enumerate(cs):groups[b.policy.key(e,0,len(e.values),C)].append(i)
            localgroups+=len(groups);forests=defaultdict(list)
            for ids in groups.values():forests[b.root(cs[ids[0]])].extend(ids)
            forestgroups+=len(forests)
            for r,ids in forests.items():
                cap=None if tuple_budget is None else max(0,tuple_budget-work)
                (a,b),m=self.factor(e,r,cap);work+=m['tuple_products'];nsem+=m['semantic_nodes_computed'];reused+=bool(m['factor_reused'])
                for i in ids:lo[i].append(a);hi[i].append(b)
        out=[]
        for i,(a,b) in enumerate(zip(lo,hi)):
            c=1 if code_bits is None else 1<<code_bits[i]
            out.append((balanced_product(a)/c,balanced_product(b)/c))
        return out,{'global_candidates':len(cs),'local_factor_groups':localgroups,'actual_forest_groups':forestgroups,
                    'syntax_nodes':len(self.arena.nodes),'syntax_cells_built':sum(x.computed for x in self.builders.values()),
                    'semantic_nodes_computed':nsem,'tuple_products':work,'factor_reused':reused,
                    'semantic_cache_records':len(self.arena.values_cache)}

def arena_controls():
    ops={'add':Operator(lambda x:x[0]+x[1]),'sub':Operator(lambda x:x[0]-x[1]),
         'mul':Operator(lambda x:x[0]*x[1])}
    C=Config({b'a':'add',b'b':'mul'},{b'a':0,b'b':1},{b'a':'L',b'b':'L'})
    E=Expr((F(1),F(2),F(3)),(b'a',b'b'));E2=Expr((F(1),F(2)),(b'a',))
    cs=[C,make_replacement(C,b'a',assoc='A'),make_replacement(C,b'b',rank=3),make_replacement(C,b'a',op='sub')]
    obs=[Observation(E,b'7\n',True,F(1,10),F(1,4)),Observation(E2,b'3\n',True,F(1,5),F(1,4))]
    A0=CorpusOracle(obs,ops);z,_=A0.evaluate_many(cs)
    A1=ArenaCorpus(obs,ops);x,m=A1.evaluate_many(cs);assert x==z
    # Association A vs L same actual forest here, different local configs.
    assert m['actual_forest_groups']<m['local_factor_groups']
    return m

class AmbiguousPlan(Exception):pass
class NoPlan(Exception):pass

def postfix(E,C,policy=None):
    """Compile single admissible parse into native operand/op instructions.
    Multiple/no parses explicitly distinguished, never pick arbitrary split.
    For normalized semantic value of unique parse, positive tree weight cancels.
    """
    p=policy or InfixPolicy();out=[]
    def rec(i,j):
        if j==i+1:out.append(('v',i));return
        es=[(k,w) for k,w in p.splits(E,i,j,C) if w]
        if not es:raise NoPlan
        if len(es)!=1:raise AmbiguousPlan
        k,w=es[0];rec(i,k);rec(k,j);out.append(('o',C.op[E.tokens[k-1]]))
    try:rec(0,len(E.values))
    except NoPlan:return 'no-parse',()
    except AmbiguousPlan:return 'ambiguous',()
    return 'single',tuple(out)

def run_postfix(values,plan,ops):
    s=[]
    for kind,i in plan:
        if kind=='v':s.append(A.typed(values[i]));continue
        y=s.pop();x=s.pop();d=ops[i]
        z=('fail',None) if x[0]=='fail' or y[0]=='fail' or (d.terms is not None and (x[0]!='rat' or y[0]!='rat')) else A.typed(d.fn((x[1],y[1])))
        s.append(z)
    assert len(s)==1;return s[0]

class PlanBank:
    """Scope-partition candidate configurations once; compile deterministic
    plans once per observed operator-sequence+group structure, independent
    of numeric values. Ambiguity fallback exact Chart; default policy only
    since custom policy may observe values.
    """
    def __init__(self,configs,ops):
        self.configs=tuple(configs);self.ops=dict(ops);self.policy=InfixPolicy()
        self.scopes={};self.plans={};self.local_groups=0;self.plan_groups=0
    def scope(self,tokens):
        k=frozenset(tokens)
        if k not in self.scopes:
            d=defaultdict(list)
            for i,C in enumerate(self.configs):d[self.policy.scope_key(k,C)].append(i)
            self.scopes[k]=tuple(tuple(v) for v in d.values())
        return self.scopes[k]
    def compile(self,E):
        key=(E.tokens,E.groups)
        if key not in self.plans:
            d=defaultdict(list);groups=self.scope(E.tokens);self.local_groups+=len(groups)
            for ids in groups:
                status,p=postfix(E,self.configs[ids[0]],self.policy)
                # Ambiguous configurations need separate actual chart
                # restrictions; don't merge ambiguity just by status.
                q=(status,p) if status!='ambiguous' else (status,ids[0])
                d[q].extend(ids)
            self.plans[key]=tuple((q,tuple(ids)) for q,ids in d.items());self.plan_groups+=len(d)
        return self.plans[key]
    def evaluate(self,E):
        out=[None]*len(self.configs);n=0;chart=None
        for (status,p),ids in self.compile(E):
            if status=='single':x={run_postfix(E.values,p,self.ops):F(1)};n+=1
            elif status=='no-parse':x={}
            else:
                if chart is None:chart=Chart(E,self.ops)
                x,_=chart.values(self.configs[p])
            for i in ids:out[i]=x
        assert all(x is not None for x in out)
        return out,n

def plan_controls():
    ops={'add':Operator(lambda x:x[0]+x[1]),'mul':Operator(lambda x:x[0]*x[1]),
         'sub':Operator(lambda x:x[0]-x[1])}
    C=Config({b'a':'add',b'b':'mul'},{b'a':0,b'b':1},{b'a':'L',b'b':'L'})
    cs=[C,make_replacement(C,b'a',assoc='A'),make_replacement(C,b'a',op='sub'),
        Config(dict(C.op),{b'a':0,b'b':0},{b'a':'A',b'b':'A'})]
    P=PlanBank(cs,ops);n=0
    for v in [(1,2,3,4),(2,3,4,5)]:
        E=Expr(tuple(map(F,v)),(b'a',b'b',b'a'))
        z,k=P.evaluate(E);assert z==[brute(E,c,ops) for c in cs];n+=k
    assert len(P.plans)==1
    return {'plan_native_evaluations':n,'plan_groups':P.plan_groups}
