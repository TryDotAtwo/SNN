"""Topology-independent whole-value effect oracle for deterministic native transforms.
Retain actual positive complete raw literals and prior tuples; unknown mass bounded.
No arbitrary controller size assumption; finite mapping realizes portable candidate.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from itertools import product
from math import prod,factorial
from heapq import heappush,heappop
import pretrain_native_fresh_lexical_20261231 as L
from pretrain_architecture_common_column_20261231 import RewardObserver,Column,Use
from pretrain_architecture_effect_synthesis_20261231 import EffectSpace,Template,Context,minimize

class Literals:
    """Common exact positive enumeration across actual source types/contexts.
    Priority sum prefix mass, a work-order heuristic not invented prior."""
    def __init__(self,sources):
        self.sources=tuple(sources);self.heap=[];self.known={};self.expanded=0;self.mass=[F(0)]*len(sources)
        self.push(b'',tuple(S.initial()for S in self.sources))
    def push(self,w,V):
        p=sum((sum(v.values(),F(0))for v in V),F(0))
        if p:heappush(self.heap,(-p,w,V))
    def advance(self,budget):
        assert isinstance(budget,int)and budget>=0
        for _ in range(budget):
            if not self.heap:break
            _,w,V=heappop(self.heap);self.expanded+=1
            q=tuple(sum((x*S.stop[i]for i,x in v.items()),F(0))for S,v in zip(self.sources,V))
            if any(q):
                self.known[w]=q
                for i,x in enumerate(q):self.mass[i]+=x
            A=set()
            for S,v in zip(self.sources,V):
                for i,x in v.items():
                    if x:A.update(S.table[i])
            for a in sorted(A):self.push(w+bytes([a]),tuple(S.step(v,a)for S,v in zip(self.sources,V)))
        assert all(0<=z<=1 for z in self.mass)
        if not self.heap:assert all(z==1 for z in self.mass)

def tuple_submeasure(ctx,known,ids,tuple_cap=None):
    """Known complete labeled allocation tuples and true submeasure weights.
    Source prior independent across groups; distinct upper denominator from
    positive known polynomial + relaxed unknown residual collisions."""
    P=ctx.program;m=len(ctx.sources);den=[];available=True;known_fraction=[];domains={}
    for g,G in enumerate(P.groups):
        n=tuple(sum(P.types[j]==t for j in G.labels)for t in range(m));f=set(G.forbidden)
        dom=[[(w,q[ids[t]])for w,q in known.items()if w not in f and q[ids[t]]]for t in range(m)]
        for t in range(m):dom[t].sort(key=lambda u:(-u[1],u[0]))
        allowed=[1-sum((S.word(w)for w in f),F(0))for S in ctx.sources]
        assert all(0<=q<=1 for q in allowed)
        K=[sum((q for w,q in d),F(0))for d in dom]
        if not G.distinct:
            if any(k and not z for k,z in zip(n,allowed)):return None,F(0),'unavailable'
            Z=F(1)
            for t,k in enumerate(n):
                if k:Z*=allowed[t]**k
            den.append(Z);known_fraction.append(prod((K[t]**k for t,k in enumerate(n)if k),start=F(1))/Z)
        else:
            zero=(0,)*m;E={zero:F(1)}
            for w,q in known.items():
                if w in f:continue
                a={zero:F(1)}
                for t,k in enumerate(n):
                    if k and q[ids[t]]:a[tuple(int(i==t)for i in range(m))]=q[ids[t]]
                E=L.poly_mul(E,a,n)
            lo=L.fp(n)*E.get(n,F(0));rem=[z-k for z,k in zip(allowed,K)];assert min(rem,default=0)>=0
            U={a:prod((rem[t]**k/F(factorial(k))for t,k in enumerate(a)if k),start=F(1))for a in L.indices(n)}
            hi=min(F(1),L.fp(n)*L.poly_mul(E,U,n).get(n,F(0)))
            assert hi>=lo
            if not hi:return None,F(0),'unavailable'
            if not lo:available=False
            den.append(hi);known_fraction.append(lo/hi)
        domains[g]=dom
    out=[];visits=0;mass=F(0);used=[set()for _ in P.groups];norm=prod(den,start=F(1));capped=False
    def go(j,V,w):
        nonlocal visits,mass,capped
        if tuple_cap is not None and visits>=tuple_cap:capped=True;return
        visits+=1
        if j==len(P.types):
            p=w/norm
            if p:out.append((V,p));mass+=p
            return
        g=P.where[j];t=P.types[j];d=P.groups[g].distinct
        for x,q in domains[g][t]:
            if capped:break
            if d and x in used[g]:continue
            if d:used[g].add(x)
            go(j+1,V+(x,),w*q)
            if d:used[g].remove(x)
    go(0,(),F(1))
    ideal=prod(known_fraction,start=F(1));assert mass<=ideal
    if not capped:assert mass==ideal
    return out,mass,'available'if available else 'unresolved'

class Factor:
    """Actual retained binding tuple fixed; all native predicates/branch
    weights known. Unknown learned whole-value effect choices relaxed."""
    def __init__(self,C,A,values,weight,learned):
        self.A=A;self.weight=weight;P=C.program
        rows=[];reach={0};uses=set()
        for i,N in enumerate(P.nodes):
            bits=sum(int(C.predicates[p].apply(values[j]))<<k for k,(j,p)in enumerate(N.tests));c=N.cases[bits];E=[]
            for e in c.edges:
                if not e.weight:continue
                if i in reach:reach.add(e.dst)
                v=[]
                for x in e.emits:
                    if isinstance(x,bytes):v.append((0,x))
                    elif x.operation==learned:
                        w=values[x.label];v.append((1,w))
                        if i in reach:uses.add(w)
                    else:v.append((0,C.operations[x.operation].apply(values[x.label])))
                E.append((e.dst,e.weight,tuple(v)))
            rows.append((c.final,E))
        self.rows=tuple(rows);self.uses=frozenset(uses);self.reach=reach
    def value(self,assignment,words):
        A=self.A;V=[None]*len(self.rows)
        for i in range(len(self.rows)-1,-1,-1):
            if i not in self.reach:continue
            f,E=self.rows[i];R=[]
            for q in range(A.n):
                v=f*A.reward[q]
                for j,p,U in E:
                    Q={q}
                    for kind,w in U:
                        if kind==0:Q={A.emit(a,w)for a in Q}
                        elif w in assignment:Q={A.emit(a,assignment[w])for a in Q}
                        else:Q={A.emit(a,b)for a in Q for b in words}
                    v+=p*max(V[j][a]for a in Q)
                R.append(v)
            V[i]=R
        return self.weight*V[0][A.start]

def components(F):
    P={}
    def root(x):
        P.setdefault(x,x)
        while P[x]!=x:x=P[x]
        return x
    for f in F:
        u=sorted(f.uses)
        for v in u:root(v)
        for v in u[1:]:P[root(v)]=root(u[0])
    C=defaultdict(list);const=[]
    for f in F:
        if f.uses:C[root(min(f.uses))].append(f)
        else:const.append(f)
    return list(C.values()),const

def solve_component(Fs,words,work_cap=None):
    W=defaultdict(Fraction_zero)
    for f in Fs:
        for w in f.uses:W[w]+=f.weight
    keys=tuple(sorted(W,key=lambda w:(-W[w],w)))
    # Feasible initial map shortest raw effect; no guessed state restriction.
    bestmap={w:words[0]for w in keys};best=sum((f.value(bestmap,words)for f in Fs),F(0));hi_unknown=[];visits=0;pruned=0;exact=1
    def value(a):return sum((f.value(a,words)for f in Fs),F(0))
    stack=[({},value({}))]
    while stack:
        a,u=stack.pop()
        if u<=best:pruned+=1;continue
        if work_cap is not None and visits>=work_cap:
            hi_unknown.append(u);hi_unknown.extend(v for _,v in stack);break
        visits+=1
        if len(a)==len(keys):best=u;bestmap=a;exact+=1;continue
        w=next(x for x in keys if x not in a)
        children=[]
        for y in words:
            z={**a,w:y};v=value(z)
            if v<=best:pruned+=1;continue
            if len(z)==len(keys):best=v;bestmap=z;exact+=1
            else:children.append((z,v))
        children.sort(key=lambda x:x[1])
        stack.extend(children)
    return bestmap,best,max([best]+hi_unknown),dict(keys=len(keys),nodes=visits,pruned=pruned,exact_improvements=exact)
def Fraction_zero():return F(0)
F0=F(0)

def realize(mapping):
    """Arbitrary finite whole-value map → minimized total raw operation.
    All unspecified inputs emit empty. Output only at STOP; no hidden copy
    of input needed. Compare actual fixed vs shared literal final code."""
    rows=[{}];out=[b'']
    for w,z in mapping.items():
        q=0
        for x in w:
            if x not in rows[q]:rows[q][x]=len(rows);rows.append({});out.append(b'')
            q=rows[q][x]
        out[q]=z
    sink=len(rows);rows.append({});out.append(b'')
    r=tuple(tuple(v.get(x,sink)for x in range(256))for v in rows)
    r,g,starts,_=minimize(r,out,[0]);R=tuple(tuple((q,b'')for q in a)for a in r)
    T=Template(starts[0],R,tuple(g),0);A=(T,())
    z=tuple(sorted(set(g),key=lambda w:(len(w),w)));j={w:i for i,w in enumerate(z)}
    U=Template(starts[0],R,tuple(j[w]for w in g),len(z));B=(U,z)
    return min((A,B),key=lambda a:len(a[0].wire(a[1])))

def oracle(contexts,lexical_budget,eta=F(0),minimum_wire=0,tuple_cap=None,work_cap=None,max_effects=None,alphabet=range(256),evaluate_candidate=False,limits=None):
    assert F(eta)>=0 and isinstance(minimum_wire,int)and minimum_wire>=0
    A=[RewardObserver(c.events)for c in contexts];M=EffectSpace(A,max_effects,alphabet)
    sources=[];seen={};ids=[]
    assert contexts and all(c.operations.count(None)==1 for c in contexts)
    for c in contexts:
        a=[]
        for s in c.sources:
            k=id(s)
            if k not in seen:seen[k]=len(sources);sources.append(s)
            a.append(seen[k])
        ids.append(tuple(a))
    U=Literals(sources);U.advance(lexical_budget);known=U.known;Fcts=[];masses=[];availability=[]
    for c,a,ix in zip(contexts,A,ids):
        V,m,st=tuple_submeasure(c,known,ix,tuple_cap);masses.append(m);availability.append(st)
        if st=='unavailable':return dict(status='unavailable')
        j=c.operations.index(None)
        Fcts.extend(Factor(c,a,v,w,j)for v,w in V)
    comps,const=components(Fcts);base=sum((f.value({},M.words)for f in const),F(0));best=base;hi=base;mapping={};stats=[]
    # Work cap per-component is explicit structural proxy, not physical time.
    for C in comps:
        p,l,h,s=solve_component(C,M.words,work_cap);mapping.update(p);best+=l;hi+=h;stats.append(s)
    residual_lo=sum((1-m)*a.range()[0]for m,a in zip(masses,A));residual_hi=sum((1-m)*a.range()[1]for m,a in zip(masses,A))
    upper=hi+residual_hi-F(eta)*minimum_wire
    if not M.complete:upper=sum((a.range()[1]for a in A),F(0))-F(eta)*minimum_wire
    T,w=realize(mapping);cp=T.wire(w);assert minimum_wire<=len(cp)
    lo=best+residual_lo-F(eta)*len(cp);true_hi=best+residual_hi-F(eta)*len(cp)
    real=None
    if evaluate_candidate and all(st=='available'for st in availability):
        op=T.materialize(w);v=F(0);ok=True
        for c in contexts:
            r=Column(c.sources,c.program,tuple(op if x is None else x for x in c.operations),c.predicates).price(c.events,limits=limits or {})
            if r['status']!='exact':ok=False;break
            v+=r['reward']
        if ok:
            real=v-F(eta)*len(cp);assert lo<=real<=true_hi and real<=upper
            lo=real
    return dict(status='optimal_reward'if lo==upper and all(s=='available'for s in availability)else 'bounded'if all(s=='available'for s in availability)else 'unresolved',upper=upper,lower=lo if all(s=='available'for s in availability)else None,
                candidate_exact=real,known_reward=best,known_upper=hi,known_mass=masses,mapping=mapping,checkpoint=cp,stats={'literal_prefixes':U.expanded,'known_literals':len(known),'retained_tuples':len(Fcts),'components':stats,'const_factors':len(const),'effect':M.stats,'candidate_wire':len(cp)})

def fixtures():
    from pretrain_architecture_common_column_20261231 import finite_source,Program,Group,Node,Case,Edge,Use,identity,Predicate
    A=finite_source({b'a':F(1)})[0];B=finite_source({b'aa':F(1)})[0]
    P=Program((0,),(Group((0,),False),),(Node((),(Case(F(0),(Edge(1,F(1),(Use(0),)),)),)),Node((),(Case(F(1),()),))),1,0)
    C=[Context((A,),P,(None,),(),{('stop',b'x'):F(1)}),Context((B,),P,(None,),(),{('stop',b'y'):F(1)})]
    return C
def test_whole():
    import json,time
    from pretrain_architecture_common_column_20261231 import finite_source,Program,Group,Node,Case,Edge,Use,identity,Predicate
    from pretrain_architecture_effect_synthesis_20261231 import synthesize,COPY,unpack_template
    C=fixtures()
    O=oracle(C,lexical_budget=16,evaluate_candidate=True)
    assert O['status']=='optimal_reward'and O['lower']==O['upper']==F(2)
    T,w=unpack_template(O['checkpoint']);assert T.materialize(w).apply(b'a')==b'x'and T.materialize(w).apply(b'aa')==b'y'
    K=Template(0,(tuple((0,0 if x==97 else COPY)for x in range(256)),),(1,),2)
    S=synthesize(K,C,F(0));assert S['status']=='optimal_declared'and S['score']==1
    # Interacting repeated/shared literals within a fixed distinct prior,
    # exact whole-value oracle vs exhaustive arbitrary effect assignments.
    X=finite_source({b'a':F(1),b'b':F(2),b'aa':F(1)})[0]
    P=Program((0,0),(Group((0,1),True),),(Node((),(Case(F(0),(Edge(1,F(1),(Use(0),b':',Use(1),Use(0))),)),)),Node((),(Case(F(1),()),))),1,0)
    E={('prefix',b'x'):F(1),('stop',b'x:y x'.replace(b' ',b'')):F(3),('prefix',b':'):F(-2),('stop',b'y:x y'.replace(b' ',b'')):F(2)}
    D=[Context((X,),P,(None,),(),E)]
    A=RewardObserver(E);M=EffectSpace([A])
    Q=oracle(D,lexical_budget=16,evaluate_candidate=True)
    brute=None;n=0
    for a in product(M.words,repeat=3):
        T,w=realize(dict(zip([b'a',b'b',b'aa'],a)))
        r=Column((X,),P,(T.materialize(w),)).price(E)['reward']
        brute=r if brute is None else max(brute,r);n+=1
    assert Q['status']=='optimal_reward'and Q['upper']==Q['lower']==brute
    # Infinite lexical support: actual retained tuple submeasure, all
    # topology bounds enclose implemented exact reference operation.
    Z=L.Source((F(1),),(F(1,2),),(((97,0,F(1,4)),(98,0,F(1,4))),))
    R=Context((Z,),P,(None,),(),E)
    ref=Column((Z,),P,(identity(),)).price(E)['reward']
    bounds=[]
    for k in [0,2,4,8]:
        U=oracle([R],lexical_budget=k,work_cap=32,tuple_cap=128)
        assert U['status']in ('bounded','unresolved','optimal_reward')and ref<=U['upper']
        bounds.append({'budget':k,'upper':str(U['upper']),'lower':str(U['lower']),'known_mass':[str(x)for x in U['known_mass']], 'stats':U['stats']})
    return {'topology_separation':{'all_transform_reward':str(O['upper']),'one_state_exact_reward':str(S['score']),'candidate_wire':len(O['checkpoint']),'states':len(unpack_template(O['checkpoint'])[0].rows),'oracle_stats':O['stats']},'interacting':{'brute_assignments':n,'optimum':str(brute),'known_mass':[str(x)for x in Q['known_mass']],'wire':len(Q['checkpoint']),'stats':Q['stats']},'infinite_reference_reward':str(ref),'infinite_bounds':bounds}
if __name__=='__main__':
 import json
 print(json.dumps(test_whole(),sort_keys=True))
