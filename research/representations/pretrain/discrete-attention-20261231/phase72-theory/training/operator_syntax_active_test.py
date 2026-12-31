"""Source-only exact symbolic active precedence and raw probe checks."""
from operator_syntax_active import *
from operator_syntax_test import priorities
import json,resource

def control():
    B=Base((b'X',b'YYY'),(1,1));T=((0,0,1,1),(0,1,0,1),(1,0,1,0));A=((b'@long',0),(b'u',0),(b'v',1));O=((b'!',T[0]),(b'#',T[1]),(b'$',T[2]));P0=Priority((1,0,1),(0,1));M=Program(B,A,O,P0,(),(0,1));W=tuple(sorted(conflicts(T,2)));K=len(T)
    menu,J=probe_menu(M,forest_records=10000);assert J['complete']and J['accessible']==len(W)
    P=minimax(K,W,menu);assert P['complete']and P['identifiable']
    # Explicit complete version-space oracle (no syntax state quotient).
    S=sorted(set(tuple(int(Q.reduce(*k))for k in W)for Q in priorities(K)));H={}
    def dp(V):
        if len(V)==1:return 0
        if V in H:return H[V]
        u=float('inf')
        for i,k in enumerate(W):
            L=tuple(x for x in V if S[x][i]==0);R=tuple(x for x in V if S[x][i]==1)
            if not L or not R:continue
            a,b=dp(L),dp(R)
            for p in menu[k]:u=min(u,max(p.cost[0]+a,p.cost[1]+b))
        H[V]=u;return u
    exact=dp(tuple(range(len(S))));assert exact==P['worst_cost']
    replay=[]
    for Q in priorities(K):
        V=Program(B,A,O,Q,(),(0,1));R=actual_policy_cost(P,V,menu);replay.append((R['actual_bytes'],R['probes']))
    assert max(a for a,b in replay)==exact
    # No nested evidence cannot distinguish any priority parser.
    shallow=[]
    for a,o,b in product(A,O,A):
        raw=a[0]+o[0]+b[0];V,_=M.counts(raw);shallow.append((raw,V))
    for Q in priorities(K):
        V=Program(B,A,O,Q,(),(0,1))
        for raw,y in shallow:assert V.counts(raw)[0]==y
    R=minimax(K,W,menu,state_cap=1);assert not R['complete']and R['lower']<=exact<=R['upper']
    allcost=sum(min(max(p.cost)for p in menu[k])for k in W)
    return dict(essential_pairs=len(W),observable_classes=len(S),probe_menu=J,symbolic_states=P['states'],explicit_subset_states=len(H),exact_worst_raw_and_answer_bytes=exact,query_every_pair_upper=allcost,max_probes=max(b for a,b in replay),all_priorities_replayed=len(replay),shallow_invariance_records=len(shallow),cap_bounds=[R['lower'],R['upper']])

def inaccessible():
    B=Base((b'X',b'Y'),(1,1));T=((1,0,1,0),);M=Program(B,((b'a',0),(b'aa',1)),((b'a',T[0]),),Priority((0,),(1,)),(),(0,1));W=tuple(conflicts(T,2));menu,J=probe_menu(M,forest_records=100000);P=minimax(1,W,menu)
    # If no pair-isolating direct witness, explicitly not a claim about
    # arbitrary longer/grouped raw observations or distributions.
    assert P['complete']
    return dict(essential=len(W),accessible=J['accessible'],declared_menu_identifiable=P['identifiable'],attempts=J['attempts'])

if __name__=='__main__':
    t=perf_counter();R=dict(control=control(),inaccessible=inaccessible());R['seconds']=perf_counter()-t;R['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(R,sort_keys=True))

