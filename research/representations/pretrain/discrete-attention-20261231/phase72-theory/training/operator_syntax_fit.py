"""OPG1 joint finite unknown operator table/atom/precedence learner.

Raw Q/A only over a declared candidate lexical-role bank; no provided parse
tree or arithmetic semantics. Exact soft code-paid likelihood, or explicitly
hard version space. Partial positive output-set charts relax shared choices
only for safe upper. Final authority actual portable decoded raw scorer.
"""
from operator_syntax import *
from dataclasses import dataclass
from math import prod

def vals(mask):
    while mask:
        b=mask&-mask;yield b.bit_length()-1;mask^=b

def singleton(x):return x>0 and not x&(x-1)

@dataclass(frozen=True)
class Flat:
    args:tuple # atom slot ints or nested Flat (explicit lexical grouping)
    ops:tuple

def flat_tokens(T):
    V=[([],[],True)]
    for typ,t in T:
        a,o,e=V[-1]
        if typ=='a' and e:
            a.append(t);V[-1]=(a,o,False)
        elif typ=='(' and e:V.append(([],[],True))
        elif typ=='o' and not e:o.append(t);V[-1]=(a,o,True)
        elif typ==')' and not e and len(V)>1:
            V.pop();A,O,E=V[-1]
            if not E:raise AssertionError('valid lexical path')
            A.append(Flat(tuple(a),tuple(o)));V[-1]=(A,O,False)
        else:raise AssertionError('valid lexical path grammar')
    if len(V)!=1 or V[0][2]:raise AssertionError('complete lexical path')
    a,o,e=V[0];return Flat(tuple(a),tuple(o))

class Lexicon:
    def __init__(self,A,O,G=()):
        self.A=tuple(sorted(A));self.O=tuple(sorted(O));self.G=tuple(G);self.X={}
        if not self.A or not self.O or len(set(self.A))!=len(self.A)or len(set(self.O))!=len(self.O)or self.G and len(self.G)!=2:raise ValueError('finite lexical-role menu')
        def add(x,t):
            if not isinstance(x,bytes)or not x:raise ValueError('nonempty raw lexeme')
            q=self.X
            for b in x:q=q.setdefault(b,{})
            q.setdefault(None,[]).append(t)
        for i,x in enumerate(self.A):add(x,('a',i))
        for i,x in enumerate(self.O):add(x,('o',i))
        if self.G:add(self.G[0],('(',0));add(self.G[1],(')',0))
    def arcs(self,raw,record_cap=None,deadline=float('inf')):
        L=[[]for _ in range(len(raw)+1)];records=0
        for i in range(len(raw)):
            if perf_counter()>=deadline:raise Refuse('lexical preparation deadline')
            q=self.X
            for j in range(i,len(raw)):
                if raw[j]not in q:break
                q=q[raw[j]]
                for t in q.get(None,()):
                    records+=1
                    if record_cap is not None and records>record_cap:raise Refuse('lexical edges')
                    L[i].append((j+1,t))
        return L,records
    def forest(self,raw,*,record_cap=None,deadline=float('inf')):
        """Legal lexical-role path DAG uses only (pos,expect atom,depth).
        Precount every valid token path and total retained path token
        records; refuse before exponential path expansion if cap fails.
        """
        L,narc=self.arcs(raw,record_cap,deadline);n=len(raw);start=(0,1,0);final=(n,0,0);states=defaultdict(set);states[0].add(start);E={};nedge=0;ns=1
        for i in range(n):
            if perf_counter()>=deadline:raise Refuse('forest prep deadline')
            for s in states.get(i,()):
                _,e,d=s;V=[]
                for j,t in L[i]:
                    k=t[0]
                    if e and k=='a':q=j,0,d
                    elif e and k=='(':q=j,1,d+1
                    elif not e and k=='o':q=j,1,d
                    elif not e and k==')' and d:q=j,0,d-1
                    else:continue
                    if q not in states[j]:states[j].add(q);ns+=1
                    V.append((q,t));nedge+=1
                    if record_cap is not None and narc+ns+nedge>record_cap:raise Refuse('valid lexical path DAG records')
                E[s]=V
        N={final:1};W={final:0}
        for i in range(n-1,-1,-1):
            for s in states.get(i,()):
                N[s]=sum(N.get(q,0)for q,t in E.get(s,()));W[s]=sum(W.get(q,0)+N.get(q,0)for q,t in E.get(s,()))
        count=N.get(start,0);tok=W.get(start,0)
        # All parsed expressions have at most two structural records
        # per token plus one wrapper. Charge transient DAG and paths.
        records=narc+ns+nedge+2*tok+count
        if record_cap is not None and records>record_cap:raise Refuse('complete valid token forest records')
        R=Counter();Q=[(start,())]if count else[]
        while Q:
            if perf_counter()>=deadline:raise Refuse('forest path materialization deadline')
            s,t=Q.pop()
            if s==final:R[flat_tokens(t)]+=1;continue
            for q,u in E.get(s,()):
                if N.get(q,0):Q.append((q,t+(u,)))
        if sum(R.values())!=count:raise AssertionError('exact lexical paths')
        return R,dict(paths=count,distinct_expressions=len(R),tokens=tok,dag_states=ns,dag_edges=nedge,records=records)

@dataclass(frozen=True)
class Domain:
    atoms:tuple # each bitmask over C
    tables:tuple # per op C² entry bitmask
    R:tuple=() # sorted ((op,op),reduce) constraints
    def fixed(self):return all(singleton(x)for x in self.atoms)and all(singleton(x)for T in self.tables for x in T)
    def with_atom(self,i,v):
        A=list(self.atoms);A[i]=1<<v;return Domain(tuple(A),self.tables,self.R)
    def with_cell(self,i,j,v):
        A=list(self.tables);T=list(A[i]);T[j]=1<<v;A[i]=tuple(T);return Domain(self.atoms,tuple(A),self.R)
    def with_relation(self,k,r):
        R=dict(self.R)
        if k in R and R[k]!=r:return None
        R[k]=r;return Domain(self.atoms,self.tables,tuple(sorted(R.items())))

class Budget:
    def __init__(self,work=None,records=None,deadline=float('inf')):
        self.cap=work;self.record_cap=records;self.deadline=deadline;self.work=0;self.peak=0
    def take(self,n=1):
        self.work+=n
        if self.cap is not None and self.work>self.cap:raise Refuse('partial chart named work')
        if perf_counter()>=self.deadline:raise Refuse('partial chart deadline')
    def rec(self,n):
        self.peak=max(self.peak,n)
        if self.record_cap is not None and n>self.record_cap:raise Refuse('partial chart memo records')

def merge_rel(R,Q):
    A=dict(R)
    for k,r in Q:
        if k in A and A[k]!=r:return None
        A[k]=r
    return tuple(sorted(A.items()))

class Partial:
    """Output-set overapprox of each legal lexical parse under shared
    finite domains and weak precedence constraints. Child assignments
    may differ ONLY in this bound. Every concrete law is included.
    """
    def __init__(self,C,D,B):
        self.C=C;self.D=D;self.B=B;self.memo={};self.relations={}
    def feasible(self,R):
        if R not in self.relations:
            self.B.take(len(R)+len(self.D.tables));self.B.rec(len(self.memo)+len(self.relations)+1);self.relations[R]=constraint_graph(len(self.D.tables),dict(R))is not None
        return self.relations[R]
    def arg(self,x,R):
        return self.D.atoms[x]if type(x)is int else self.span(x,0,len(x.args)-1,R)
    def span(self,E,i,j,R):
        k0=(E,i,j,R)
        if k0 in self.memo:return self.memo[k0]
        self.B.take()
        if i==j:z=self.arg(E.args[i],R)
        else:
            z=0;full=(1<<self.C)-1
            for q in range(i,j):
                a=E.ops[q];V=[]
                for t in range(i,q):V.append(((E.ops[t],a),1))
                for t in range(q+1,j):V.append(((a,E.ops[t]),0))
                S=merge_rel(R,V)
                if S is None or not self.feasible(S):continue
                X=self.span(E,i,q,S);Y=self.span(E,q+1,j,S)
                for x in vals(X):
                    for y in vals(Y):
                        self.B.take();z|=self.D.tables[a][x*self.C+y]
                if z==full:break
        self.B.rec(len(self.memo)+len(self.relations)+1);self.memo[k0]=z;return z
    def possible(self,E):return self.span(E,0,len(E.args)-1,self.D.R)

def table_lower(T,C):
    dense=1+(C*C*(C-1).bit_length()+7)//8;best=dense
    for d in range(C):
        R=[(i,min(len(put(y))for y in vals(m)))for i,m in enumerate(T)if not m>>d&1]
        best=min(best,1+len(put(d))+len(put(len(R)))+sum(len(put(i))+c for i,c in R))
    return best

def fee_lower(B,L,D,gate):
    n=4+len(field(B.wire()))+len(put(len(L.A)))+sum(len(field(x))+min(len(put(v))for v in vals(m))for x,m in zip(L.A,D.atoms))
    n+=len(put(len(L.O)))+sum(len(field(x))+table_lower(T,B.C)for x,T in zip(L.O,D.tables));n+=1+sum(len(field(x))for x in L.G)+sum(len(put(t))for t in gate)
    S=1
    if all(singleton(x)for T in D.tables for x in T):
        T=tuple(tuple(x.bit_length()-1 for x in R)for R in D.tables);K=len(T);W=conflicts(T,B.C);S=min(3,1+(len(W)+7)//8) # min L=1 packed rank bytes
    return n+S-len(B.wire())

def ratio_power(P,Q,n,cap,deadline):
    if perf_counter()>=deadline:raise Refuse('exact objective deadline')
    if not Q:return F(0)
    if cap is not None and (P.numerator.bit_length()+P.denominator.bit_length()+n*(Q.numerator.bit_length()+Q.denominator.bit_length()))>cap:raise Refuse('exact objective product operands')
    return P*Q**n

def mulfee(P,fee,cap,deadline):
    if fee<0:raise AssertionError('actual grammar extension fee')
    if cap is not None and 8*fee>cap:raise Refuse('fee operand width')
    return ratio_power(P,F(1,1<<(8*fee)),1,cap,deadline)

def ceil_log2(x):
    if not x>0:raise ValueError('positive ratio')
    p=x.numerator;q=x.denominator;k=p.bit_length()-q.bit_length()
    if k>=0:return k+int(p>q<<k)
    return k+int(p<<(-k)>q)

def compile_examples(B,L,examples,record_cap,deadline):
    E=Counter()
    for raw,y,n in examples:
        if not isinstance(raw,bytes)or y not in B.outputs or type(n)is not int or n<=0:raise ValueError('raw Q/A and exact count')
        E[raw,B.outputs.index(y)]+=n
    F0={};meta={};records=0;af=[0]*len(L.A);of=[0]*len(L.O);pf=Counter()
    def freq(e,n):
        for x in e.args:
            if type(x)is int:af[x]+=n
            else:freq(x,n)
        for i,x in enumerate(e.ops):
            of[x]+=n
            for y in e.ops[i+1:]:pf[x,y]+=n
    for raw,y in E:
        if raw in F0:continue
        G,R=L.forest(raw,record_cap=None if record_cap is None else max(0,record_cap-records),deadline=deadline);F0[raw]=G;meta[raw]=R;records+=R['records']
        if record_cap is not None and records>record_cap:raise Refuse('complete corpus forest records')
    for(raw,y),n in E.items():
        for e,m in F0[raw].items():freq(e,n*m)
    return E,F0,dict(records=records,distinct_raw=len(F0),valid_paths=sum(R['paths']for R in meta.values()),distinct_expr=sum(R['distinct_expressions']for R in meta.values()),atom_frequency=af,operator_frequency=of,pair_frequency=pf)

def bound(B,L,D,E,F0,gate,budget,cap,deadline,hard):
    if constraint_graph(len(L.O),dict(D.R))is None:return F(0)
    P=Partial(B.C,D,budget);a,b=gate;B0=B.law();v=F(1);cache={}
    for(raw,y),n in E.items():
        G=F0[raw];tot=sum(G.values())
        if not tot:
            if hard:return F(0)
            continue
        if raw not in cache:cache[raw]=[(P.possible(e),m)for e,m in G.items()]
        u=sum(m for mask,m in cache[raw]if mask>>y&1)
        if hard and u!=tot:return F(0)
        q=(a*B0[y]+b*F(u,tot))/(a+b);v=ratio_power(v,q/B0[y],n,cap,deadline)
    return mulfee(v,fee_lower(B,L,D,gate),cap,deadline)

def program(B,L,D,P,gate):
    return Program(B,tuple((x,m.bit_length()-1)for x,m in zip(L.A,D.atoms)),tuple((x,tuple(m.bit_length()-1 for m in T))for x,T in zip(L.O,D.tables)),P,L.G,gate)

def exact_candidate(B,L,M,E,gate,cap,deadline,hard,budget=None):
    z=M.wire();X=Program.read(z);A=B.law();R=F(1)
    for(raw,y),n in E.items():
        if perf_counter()>=deadline:raise Refuse('decoded raw candidate deadline')
        remaining=None if budget is None or budget.cap is None else max(0,budget.cap-budget.work)
        V,H=X.counts(raw,record_cap=None if budget is None else budget.record_cap,work_cap=remaining,deadline=deadline);s=sum(V)
        if budget is not None:budget.rec(H['lexical_records']+H['chart_records']);budget.take(H['work']+H['lexical_records']+len(raw))
        if hard and(not s or V[y]!=s):return X,F(0)
        q=A[y]if not s else (gate[0]*A[y]+gate[1]*F(V[y],s))/sum(gate)
        R=ratio_power(R,q/A[y],n,cap,deadline)
    return X,mulfee(R,len(z)-len(B.wire()),cap,deadline)

def learn(B,L,examples,*,gate=(1,7),initial=None,hard=False,node_cap=None,record_cap=None,work_cap=None,syntax_states=None,bit_cap=None,frontier_cap=None,deadline=float('inf')):
    """Finite exact joint all-use code-paid search for declared lexical
    bank, arbitrary table cells and legal weak priority syntax. OFF base
    feasible in soft mode. Hard mode constrains native target law=1.
    Initial.R admits behaviors having some satisfying weak-order
    representative; neutral hidden syntax constraints are NOT preserved
    by denotation quotient/decoder. Resource counts cover named forest,
    partial and exact decoded chart/leaf scans, not all Python memory.
    """
    t0=perf_counter();examples=tuple(examples);C=B.C;K=len(L.O);full=(1<<C)-1;D0=initial or Domain((full,)*len(L.A),tuple((full,)*(C*C)for _ in L.O));B0=B.law()
    if len(D0.atoms)!=len(L.A)or len(D0.tables)!=K or any(len(T)!=C*C for T in D0.tables)or any(not type(x)is int or not 0<x<=full for x in D0.atoms)or any(not type(x)is int or not 0<x<=full for T in D0.tables for x in T):raise ValueError('finite atom/table domain')
    if min(gate)<0 or not sum(gate)or gcd(*gate)!=1:raise ValueError('positive proper gate ABI')
    # Universal log ceiling remains valid if named product cap refuses.
    ceiling=sum(n*ceil_log2(1/B0[B.outputs.index(y)])for raw,y,n in examples);best=None if hard else B;ratio=F(0)if hard else F(1);reason=None;visited=pruned=leaves=0;complete=False;meta={};Q=[];pending=[]
    try:
        E,F0,J=compile_examples(B,L,examples,record_cap,deadline);meta.update({k:v for k,v in J.items()if k!='pair_frequency'});B1=Budget(work_cap,None if record_cap is None else max(0,record_cap-J['records']),deadline)
        Q=[(D0,None)]
        while Q:
            if perf_counter()>=deadline or(node_cap is not None and visited>=node_cap):reason='frontier cap/deadline';break
            D,U0=Q.pop();visited+=1
            try:U=bound(B,L,D,E,F0,gate,B1,bit_cap,deadline,hard)
            except (Refuse,RecursionError):
                Q.append((D,U0));raise
            if U<=ratio:pruned+=1;continue
            V=[]
            for i,m in enumerate(D.atoms):
                if not singleton(m):V.append((J['atom_frequency'][i],m.bit_count(),0,i,0,m))
            for i,T in enumerate(D.tables):
                for j,m in enumerate(T):
                    if not singleton(m):V.append((J['operator_frequency'][i],m.bit_count(),1,i,j,m))
            if V:
                _,_,typ,i,j,m=max(V)
                V0=[(D.with_atom(i,v)if typ==0 else D.with_cell(i,j,v),U)for v in vals(m)]
                if frontier_cap is not None and len(Q)+len(V0)>frontier_cap:Q.append((D,U));raise Refuse('frontier domain records')
                Q.extend(V0)
                continue
            T=tuple(tuple(v.bit_length()-1 for v in R)for R in D.tables);W=conflicts(T,C);R=dict(D.R);un=[k for k in W if k not in R]
            if un:
                k=max(un,key=lambda k:(J['pair_frequency'].get(k,0),k))
                V0=[]
                for r in(0,1):
                    A=D.with_relation(k,r)
                    if A is not None and constraint_graph(K,dict(A.R))is not None:V0.append((A,U))
                if frontier_cap is not None and len(Q)+len(V0)>frontier_cap:Q.append((D,U));raise Refuse('frontier relation records')
                Q.extend(V0)
                continue
            # All behaviors fixed; neutral syntax decisions unobservable
            # to raw law. Minimum physical packed rank over complete
            # observable signature (do not keep neutral incidental bits).
            S={k:R[k]for k in W};P,H=minimum_priority(K,S,state_cap=syntax_states,deadline=deadline)
            if P is None:raise AssertionError('feasible signature')
            if not H['complete']:pending.append(U)
            leaves+=1;M=program(B,L,D,P,gate)
            try:X,z=exact_candidate(B,L,M,E,gate,bit_cap,deadline,hard,B1)
            except (Refuse,RecursionError):
                Q.append((D,U));raise
            if z>ratio:best=X;ratio=z
        complete=not Q and not pending
        meta['named_partial_and_decoded_chart_work']=B1.work;meta['peak_named_chart_records']=B1.peak
    except (Refuse,RecursionError) as e:reason='recursive syntax resource refusal' if isinstance(e,RecursionError)else str(e)
    if complete:U=ratio
    else:
        P=[u for d,u in Q]+pending
        # Unknown bound uses universal integer log ceiling, not an
        # unbounded large rational fabricated after a resource refusal.
        U=None if not P or any(x is None for x in P)else max([ratio]+P)
    upper=ceil_log2(U)if U is not None and U>0 else ceiling if not complete else None
    return best,ratio,dict(complete=complete,hard=hard,reason=reason,visited=visited,pruned=pruned,leaf_actual_replays=leaves,pending=len(Q)+len(pending),paid_ratio_numerator_bits=ratio.numerator.bit_length(),paid_ratio_denominator_bits=ratio.denominator.bit_length(),paid_ceiling_bits=upper,actual_bytes=None if best is None else len(best.wire()),seconds=perf_counter()-t0,scope='declared finite lexical-role/cell/gate menu; actual decoded finite answer likelihood; hard mode explicitly native target=1; named caps not hard RSS/wall',**meta)

def learn_precedence_known(M,answers):
    """Use only hard deterministic denotation responses to unambiguous
    actual raw 2-op queries (not stochastic/noisy sampled labels). Every accepted bit
    has an explicit mixed-rotation witness; no teacher parse labels.
    """
    R={};K=len(M.ops);n=0;T=M.tables;B=M.base;W=conflicts(T,B.C)
    for raw,y in answers:
        if y not in B.outputs:raise ValueError('opaque answer')
        u,V=M.unique(M.lex(raw))
        if u!=1 or tuple(t for t,v in V)!=('a','o','a','o','a'):continue
        x,a,z,b,w=(v for t,v in V);L=T[b][T[a][x*B.C+z]*B.C+w];H=T[a][x*B.C+T[b][z*B.C+w]]
        if L==H:continue
        j=B.outputs.index(y)
        if j not in(L,H):raise ValueError('inconsistent learned operator/raw response')
        k=a,b;r=int(j==L)
        if k in R and R[k]!=r:raise ValueError('inconsistent raw precedence')
        R[k]=r;n+=1
    P=canonical_priority(K,R)
    if P is None:raise ValueError('weak precedence not feasible')
    return P,R,dict(observed_witnesses=n,nonneutral_pairs=len(W),unresolved_pairs=tuple(k for k in W if k not in R),all_length_identified=set(W)<=set(R))

