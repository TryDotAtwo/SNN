"""Exact source-only joint operator syntax learning controls."""
from operator_syntax_fit import *
from operator_syntax_test import priorities
from random import Random
import json,resource

def joint():
    B=Base((b'X',b'Y'),(1,1));A=((b'@u',1),(b'@v',0));O=((b'#j',(1,0,0,1)),(b'#k',(0,1,0,0)));P=Priority((1,0),(0,1));M=Program(B,A,O,P,(),(0,1));L=Lexicon([x for x,v in A],[x for x,t in O]);gate=(1,7)
    # Fixed generic missing-cell pattern, no tuning from outcome.
    E=[]
    for x,v in A:E.append((x,B.outputs[v]))
    for i,j,k in product(range(2),repeat=3):
        if (i,j,k)in ((0,0,0),(1,1,1)):continue
        raw=A[j][0]+O[i][0]+A[k][0];q,_=M.law(raw);E.append((raw,B.outputs[q.index(1)]))
    for x,a,y,b,z in product(range(2),repeat=5):
        raw=A[x][0]+O[a][0]+A[y][0]+O[b][0]+A[z][0];q,_=M.law(raw);E.append((raw,B.outputs[q.index(1)]))
    # Actual universal full dense+rank wire upper for declared bank,
    # derive integer repeated evidence count from fee, not a chosen fit.
    Bmax=4+len(field(B.wire()))+len(put(len(A)))+sum(len(field(x))+1 for x,v in A)+len(put(len(O)))+sum(len(field(x))+2 for x,t in O)+1+len(put(gate[0]))+len(put(gate[1]))+4-len(B.wire())
    R=1
    while 15**R<=1<<(8*Bmax):R+=1
    E0=[(x,y,R)for x,y in E];X,z,J=learn(B,L,E0,gate=gate,record_cap=1000000,work_cap=50000000,bit_cap=10000000)
    assert J['complete']and isinstance(X,Program)and z>1
    # Independent complete finite candidate oracle, using direct unique
    # lexical token eval and actual wire, exact integer paid comparison.
    F0={x:L.forest(x)[0]for x,y in E};Z=[];Y=[]
    for x,y in E:
        assert sum(F0[x].values())==1;e=next(iter(F0[x]));Z.append((e.args,e.ops));Y.append(B.outputs.index(y))
    t=perf_counter();best=None;bestm=None;num=0
    for av in product(range(2),repeat=2):
        for vv in product(range(2),repeat=8):
            T=(vv[:4],vv[4:]);ops=tuple((x,t0)for (x,_),t0 in zip(O,T))
            for P0 in priorities(2):
                N=Program(B,tuple((x,v)for (x,_),v in zip(A,av)),ops,P0,(),gate);c=0
                for (args,oo),y in zip(Z,Y):
                    a=[]
                    for i,x in enumerate(args):
                        a.append(('a',av[x]))
                        if i<len(oo):a.append(('o',oo[i]))
                    c+=N.eval_tokens(a)==y
                fee=len(N.wire())-len(B.wire());key=(c,-fee)
                if best is None or key>best:best=key;bestm=N
                num+=1
    brute=perf_counter()-t;correct,negfee=best
    # R derives lexicographic c then fee exact product ordering;
    # compare selected proper ratio, including all repeated observations.
    ref=F(15,8)**(R*correct)*F(1,8)**(R*(len(E)-correct))*F(1,1<<(-8*negfee))
    assert z==ref and correct==len(E)
    # Actual all-length table+priority recovery, or report genuine
    # residual ambiguity if multiple compatible tables remain.
    eq=(X.atoms==M.atoms and X.tables==M.tables and equivalent(X.tables,2,X.priority,M.priority))
    # Known table semantic witnesses from raw Q/A only.
    probes=[]
    for(a,b),(x,y,w,L0,R0)in conflicts(M.tables,2).items():
        inv={v:k for k,v in A};raw=inv[x]+O[a][0]+inv[y]+O[b][0]+inv[w];p,_=M.law(raw);probes.append((raw,B.outputs[p.index(1)]))
    Q,S,H=learn_precedence_known(M,probes);assert H['all_length_identified']and equivalent(M.tables,2,Q,M.priority)
    return dict(raw_distinct=len(E),repeat_count_derived=R,code_upper=Bmax,actual_bytes=len(X.wire()),full_grid_models=num,direct_reference_seconds=brute,all_depth2_recovered_behavior=eq,decoded_atoms=X.atoms[0][1:] + X.atoms[1][1:],decoded_tables=X.tables,decoded_priority=[X.priority.rank,X.priority.assoc],known_precedence_query_count=len(probes),known_precedence_query_bytes=sum(len(x)for x,y in probes),learner=J,paid_log2_floor=ceil_log2(z)-1)

def ambiguous():
    B=Base((b'X',b'Y'),(1,1));A=(b'a',b'aa',b'b');O=(b'a',b'ab');G=(b'b',b'aa');L=Lexicon(A,O,G);M=Program(B,tuple(zip(A,(0,1,1))),((b'a',(1,0,1,0)),(b'ab',(0,0,1,1))),Priority((0,1),(1,0)),G,(1,3));n=0;nonzero=0
    for k in range(1,6):
        for a in product(b'ab',repeat=k):
            raw=bytes(a);F0,J=L.forest(raw,record_cap=100000);V,_=M.counts(raw)
            assert sum(F0.values())==sum(V);n+=1;nonzero+=sum(V)>0
    # Partial set/candidate bound independently compare all full K1
    # tables and two assoc choices on actual ambiguous raw strings.
    L=Lexicon((b'a',b'aa'),(b'a',));B=Base((b'X',b'Y'),(1,1));D=Domain((1,2),((3,3,3,3),));E=[(b'aaaaa',b'X',2),(b'aaaaaa',b'Y',2),(b'aaa',b'X',2)];E0,F0,J=compile_examples(B,L,E,100000,float('inf'));U=bound(B,L,D,E0,F0,(1,3),Budget(),None,float('inf'),False);count=0
    for T in product(range(2),repeat=4):
        for P in priorities(1):
            N=Program(B,((b'a',0),(b'aa',1)),((b'a',T),),P,(),(1,3));X,z=exact_candidate(B,L,N,E0,(1,3),None,float('inf'),False);assert z<=U;count+=1
    return dict(raw_forest_counts=n,valid=nonzero,actual_partial_bound_models=count)

if __name__=='__main__':
    t=perf_counter();R=dict(joint=joint(),ambiguity=ambiguous());R['seconds']=perf_counter()-t;R['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(R,sort_keys=True))

