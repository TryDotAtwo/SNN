"""Source-only exact state structure acquisition controls."""
from positional_state_learning import *
from itertools import permutations
from random import Random
from time import perf_counter
import json,resource

def canonical(S):
    C={};return tuple(C.setdefault(v,len(C))for v in S)
def direct_trace(T,ops):
    S=[0]*T.n
    for a,c,b in T.edges:S[b]=ops[c][S[a]]
    return canonical(S)
def direct_rows(n,rev):return tuple(permutations(range(n)))if rev else tuple(product(range(n),repeat=n))

def row_library():
    r=Random(93);N=0;M=0;gauge=0
    for rev in (False,True):
        for n in (1,2,3,4):
            R=direct_rows(n,rev)
            for z in range(16):
                v=r.choice(R);p=tuple((i,x)for i,x in enumerate(v)if r.randrange(2))
                a=complete_op(n,p,rev)
                assert len(op_wire(a))==min(len(op_wire(row))for row in R if all(row[i]==x for i,x in p))
                assert op_read(op_wire(a),n)==a;N+=1
                order=list(range(n));r.shuffle(order);b=[0]*n
                for i,x in enumerate(a):b[order[i]]=order[x]
                assert len(op_wire(a))==len(op_wire(tuple(b)));gauge+=1
        for z in range(16):
            n=2 if z%3 else 3;R=direct_rows(n,rev);symbols=(0,1,2)if n==2 else(0,1)
            P=[]
            for c in symbols:
                v=r.choice(R);p=tuple((i,x)for i,x in enumerate(v)if r.randrange(2))
                P.append((c,p))
            A=Trace((),tuple(P),n,rev);X,S=min_library(A);assert S['complete']
            D=[tuple(row for row in R if all(row[i]==x for i,x in p))for c,p in P]
            b=min(len(library_from(n,y,tuple((bytes((c,)),z)for c,z in zip(symbols,vs))).wire())for vs in product(*D)for y in R)
            assert len(X.wire())==b;M+=1
    return dict(row_completions=N,library_completions=M,gauge_controls=gauge)

def folds():
    r=Random(72);cases=0;total=0;constraints=0;least=0
    for docs in ((b'\0\1\0',b'\1\0'),(b'\0\0',b'\0\1',b'\1\1'),(b'\0\1\1',b'\1\0\0')):
        T=Trie(docs);alphabet=tuple(sorted({c for a,c,b in T.edges}))
        for rev in (True,False):
            cap=3;D=set()
            for n in range(1,cap+1):
                R=direct_rows(n,rev)
                for q in product(R,repeat=len(alphabet)):D.add(direct_trace(T,dict(zip(alphabet,q))))
            E={canonical(a.states)for a in traces(T,rev,cap)}
            assert E==D;cases+=1;total+=len(E)
            for _ in range(10):
                eq=tuple((r.randrange(T.n),r.randrange(T.n))for i in range(r.randrange(3)))
                ne=tuple((r.randrange(T.n),r.randrange(T.n))for i in range(r.randrange(3)))
                F0=fold(T,eq,ne,rev)
                Q={v for v in D if all(v[a]==v[b]for a,b in eq)and all(v[a]!=v[b]for a,b in ne)}
                S={canonical(a.states)for a in traces(T,rev,cap,eq,ne)}
                assert S==Q;constraints+=1
                if F0 is None:assert not Q
                else:
                    for v in Q:assert all(v[a]==v[b]for a in range(T.n)for b in range(a)if F0.partition[a]==F0.partition[b]);least+=1
    return dict(cases=cases,distinct_partitions=total,constrained=constraints,least_closure_checks=least)

def matrix_control():
    old=Model(b'U2',2,(1,1));T=Trie((b'\0\1\0',b'\1\0\1'));L=Ledger(T.docs,old,lambda h,y:F(1,2)if y in(0,1)else F(0),())
    N=0;D=0
    for A in traces(T,False,2,exact_states=2):
        lib,_=min_library(A);U=StateLedger(L,T,A,lib)
        for s in (1,2):
            X=StateModel(old,lib,s);cap=len(X.wire())+3
            V=tuple(matrices(old,lib,s,(0,1,2),cap,L.B))
            direct=set()
            for t in product(range(3),repeat=4):
                C=tuple((a,b,t[2*a+b])for a in range(2)for b in range(2)if t[2*a+b]!=s-1)
                Y=StateModel(old,lib,s,C)
                if len(Y.wire())<=cap:direct.add(Y.wire())
            assert {x.wire()for x in V}==direct;D+=len(direct)
            # one complete+censor inversion per state partition and scale
            if V:
                Y=StateModel.read(V[-1].wire(),old);Q=U.raw(Y);R=Counter()
                for w in T.docs:atom(R,observer_prefix(Y,w,L.base,(0,1))*2**len(w))
                assert cmp(Q,R)==0;N+=1
    return dict(state_raw=N,matrix_wires=D)

if __name__=='__main__':
    s=perf_counter();a=row_library();b=folds();c=matrix_control();print(json.dumps(dict(row=a,fold=b,matrix=c,total_seconds=perf_counter()-s,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
