"""Source-only operator syntax proof controls."""
from operator_syntax import *
from random import Random
import json,resource

def priorities(K):
    for n in range(1,K+1):
        for r in product(range(n),repeat=K):
            if set(r)!=set(range(n)):continue
            for a in product((0,1),repeat=n):yield Priority(r,a)

def constraints_control():
    K=3;A=list(priorities(K));q=Random(29);n=0;m=0
    for _ in range(200):
        R={(a,b):q.randrange(2)for a,b in product(range(K),repeat=2)if q.randrange(3)}
        V=[P for P in A if all(P.reduce(*k)==r for k,r in R.items())];P=canonical_priority(K,R);Q,J=minimum_priority(K,R)
        assert (P is not None)==bool(V)==(Q is not None)
        if V:
            assert J['complete']and len(Q.assoc)==min(len(x.assoc)for x in V);n+=1
            F0,H=minimum_priority(K,R,state_cap=1);assert F0 is not None and H['lower_levels']<=len(Q.assoc);m+=1
    return dict(all_priorities=len(A),partial_systems=200,feasible=n,cap_controls=m)

def semantics_control():
    B=Base((b'X',b'Y'),(1,1));T=((0,0,1,1),(0,1,0,1),(1,0,1,0));K=len(T);A=list(priorities(K));R=defaultdict(list)
    for P in A:R[tuple(observable(T,2,P).items())].append(P)
    O=tuple((bytes([65+i]),t)for i,t in enumerate(T));atoms=((b'x',0),(b'y',1));n=0;code=set()
    for V in R.values():
        models=[Program(B,atoms,O,P,(),(0,1))for P in V]
        for M in models:
            z=M.wire();Q=Program.read(z);assert equivalent(T,2,M.priority,Q.priority);code.add(len(z))
        for L in range(1,5):
            for ops in product(range(K),repeat=L-1):
                for vals in product(range(2),repeat=L):
                    w=[]
                    for i,a in enumerate(vals):
                        w.append(('a',a))
                        if i<len(ops):w.append(('o',ops[i]))
                    y=models[0].eval_tokens(w)
                    for M in models[1:]:assert M.eval_tokens(w)==y;n+=1
    # Different observable signatures have direct raw depth2 witnesses.
    A0=[v[0]for v in R.values()];k0=0
    for i,P in enumerate(A0):
        for Q in A0[i+1:]:
            k,w=shortest_witness(T,2,P,Q);assert w[-1]!=w[-2];k0+=1
    # Nontransitive arbitrary reduce table counterexample (not a weak-order parser).
    f=(1,0,1,0);g=(0,0,1,1);h=f;a=b=c=d=0
    assert (apply(g,2,apply(f,2,a,b),c)==apply(f,2,a,apply(g,2,b,c)))
    y0=apply(h,2,apply(g,2,apply(f,2,a,b),c),d);y1=apply(f,2,a,apply(h,2,apply(g,2,b,c),d));assert y0!=y1
    return dict(priorities=len(A),behavior_classes=len(R),neutral_rotational_denotations=n,direct_witness_pairs=k0,physical_code_sizes=sorted(code),nontransitive_outputs=[y0,y1])

def ambiguity():
    B=Base((b'X',b'Y'),(2,1));A=((b'a',0),(b'aa',1),(b'b',1));O=((b'a',(1,0,1,0)),(b'ab',(0,0,1,1)));M=Program(B,A,O,Priority((0,1),(1,0)),(b'b',b'aa'),(1,3));Q=Program.read(M.wire());n=0;amb=0;parsed=0;maxchart=0
    for k in range(1,8):
        for a in product(b'ab',repeat=k):
            raw=bytes(a);L=M.lex(raw);V=[0]*2
            def walk(i,T):
                if i==len(raw):
                    y=M.eval_tokens(T)
                    if y is not None:V[y]+=1
                else:
                    for j,t in L[i]:walk(j,T+[t])
            walk(0,[]);P,J=M.counts(raw,force_chart=True);R,K=M.counts(raw)
            assert P==tuple(V)==R and Q.counts(raw)[0]==P
            q,_=M.law(raw);assert sum(q)==1 and min(q)>0;n+=1;amb+=sum(V)>1;parsed+=sum(V)>0;maxchart=max(maxchart,J['chart_records'])
    return dict(raw_strings=n,ambiguous_valid=amb,valid=parsed,max_chart_records=maxchart,actual_wire=len(M.wire()))

def shallow():
    B=Base((b'X',b'Y'),(1,1));A=((b'@u',0),(b'@v',1));O=((b'#j',(1,0,0,1)),(b'#k',(0,1,0,0)));M=Program(B,A,O,Priority((1,0),(0,1)),(),(0,1))
    E=[(x,B.outputs[v])for x,v in A]
    for a,o,b in product(A,O,A):
        x=a[0]+o[0]+b[0];q,_=M.law(x);E.append((x,B.outputs[q.index(1)]))
    X,T,J=recover_atomic_pairs(B,[x for x,v in A],[x for x,t in O],E,gate=(0,1))
    assert X==dict(A)and not J['unobserved_cells'] and tuple(T[j,a,b]for j,a,b in product(range(2),repeat=3))==tuple(v for x,t in O for v in t)
    return dict(raw_shallow_records=len(E),recovered_cells=len(T))

if __name__=='__main__':
    t=perf_counter();R=dict(constraints=constraints_control(),semantics=semantics_control(),ambiguity=ambiguity(),shallow=shallow());R['seconds']=perf_counter()-t;R['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(R,sort_keys=True))

