"""Exact broad existence-only static graph quotient (no raw loader).

Consumer contract: final append-only typed positive relational support,
pure equality/repeated variables and positive existential/conjunctive
or positive recursive Boolean queries; arbitrary functions of CLOSED
Boolean responses. For current query Bind, both 'some complete binding'
and 'some bound pattern witness' are positive existential statements.
Ordinary nonnegative COUNT->nonzero is existential, as is Boolean
semiring readout. Explicit distinctness/exact alias inequality, count
threshold >=2, exact counts, residue nonzero with cancellation, raw
lexical/extra positional observations and arbitrary structural recurrence
are NOT covered. Query marker colors optionally preserve fixed observed
query constants (absent markers stay outside graph domain).

Every accepted typed vertex fold is an exact retraction. Each folded
graph is mutually homomorphic to original, but greedy one-vertex
retractions need not reach its global core. Exact iso of folded graphs
therefore proves equivalence; it can miss other homomorphic merges.
Free proper old-relative head per proved class yields safe upper.
"""
from collections import defaultdict
from fractions import Fraction as F
from math import ceil
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused,ticks
from pst_exposure_upper import Stats,mixture_upper
from append_static_graph_upper import incidence,Classes,_cells,_graph_cells

def folded_incidence(G,L):
    """Exact anonymous support retract. Original G from incidence();
    retains actual active typed vertices even if isolated, rows are
    ordered full port tuples, row multiplicities ignored ONLY under
    declared positive-existence consumer contract.
    """
    C,A=G;H=Arena(L);D=defaultdict(set);uses=defaultdict(set);types=defaultdict(set)
    V={i for i,c in enumerate(C) if c[0]==0}
    missing=tuple(i for i,c in enumerate(C) if c[0]==3)
    marks={i:frozenset(C[i][2]) for i in V}
    removed=tests=0
    try:
        H.add(4*len(V)+sum(2+len(marks[i]) for i in V))
        for i in V:types[C[i][1]].add(i)
        for i,c in enumerate(C):
            if c[0]!=1:continue
            r=c[1];P=[]
            for j in A[i]:
                if C[j][:2]!=(2,r) or len(A[j])!=2:raise ValueError('actual ordered incidence port')
                b=next((v for v in A[j] if v!=i),None)
                if b not in V:raise ValueError('actual typed relational value')
                P.append((C[j][2],b))
            a=tuple(v for j,v in sorted(P))
            if tuple(j for j,v in sorted(P))!=tuple(range(len(P))):raise ValueError('actual complete ordered incidence row')
            if a not in D[r]:
                H.add(3+len(a)+len(set(a)));D[r].add(a)
                for x in set(a):uses[x].add((r,a))
        while True:
            chosen=None
            for u in sorted(V):
                for v in sorted(types[C[u][1]]):
                    if u==v or not marks[u]<=marks[v]:continue
                    tests+=1;L.charge(1+len(uses[u]))
                    # Check ALL affected tuples; repeated u ports
                    # replaced simultaneously by the same typed v.
                    if all(tuple(v if x==u else x for x in a) in D[r] for r,a in uses[u]):
                        chosen=u,v;break
                if chosen is not None:break
            if chosen is None:break
            u,v=chosen
            # Images of affected rows already exist and contain no u.
            # Removing u rows leaves exact retract image, no new facts.
            B=tuple(uses[u]);L.charge(1+sum(len(a) for r,a in B))
            for r,a in B:
                D[r].remove(a)
                for x in set(a):uses[x].remove((r,a))
            V.remove(u);types[C[u][1]].remove(u);removed+=1
        Q=[];E=[];I={}
        def node(c):
            i=len(Q);H.add(3+_cells(c));Q.append(c);E.append([]);return i
        def edge(i,j):
            H.add(2);E[i].append(j);E[j].append(i)
        for i in sorted(V)+list(missing):I[i]=node(C[i])
        for r,B in sorted(D.items()):
            for a in sorted(B):
                i=node((1,r,1))
                for j,v in enumerate(a):
                    p=node((2,r,j));edge(i,p);edge(p,I[v])
        H.add(_graph_cells((Q,E)));R=tuple(Q),tuple(tuple(sorted(a)) for a in E)
        return R,H,removed,tests
    except BaseException:H.close();raise

def upper(T,answers,Y,By,bits,*,prior_only=False,bind_query=False,fee_floor=0,required=0,positive_existence_certified=False):
    """Actual full-source proper-head upper. A resource-refused fold/iso
    leaves that and ALL unclassified frames at perfect target mass,
    never excludes a broader family. The caller's explicit consumer
    certificate is REQUIRED: this quotient is invalid for count or
    arbitrary exact alias/disequality observations.
    """
    if not positive_existence_certified or not T.sealed or type(bits) is not int or bits<2 or type(fee_floor) is not int or fee_floor<0 or type(required) is not int:
        raise ValueError('actual complete positive-existence observer contract')
    S=1<<bits;A0=tuple(answers);I={y:i for i,y in enumerate(A0)}
    Y=tuple(Y);By=tuple(tuple(map(F,p)) for p in By);N=len(Y)
    if len(I)!=len(A0) or not N or N!=len(T.frames) or len(By)!=N or any(y not in I for y in Y) or any(len(p)!=2 or not 0<p[0]<=p[1]<=1 for p in By):
        raise ValueError('actual same-frame old target mass')
    cap=tuple(ticks(1/p[0],bits)[1] for p in By);ceiling=sum(cap);unknown=ceiling
    L=T.L;W=T.W;H=Arena(L);token=object();C=Classes(L,token);D={}
    done=removed=tests=0;reason=None
    try:
        for j,(f,y,p) in enumerate(zip(T.frames,Y,By)):
            B=G0=None
            try:
                W.charge(1+len(f.events),kind='actual positive append graph congruence')
                G,G0=incidence(T.S,f,L,prior_only=prior_only,bind_query=bind_query)
                R,B,a,b=folded_incidence(G,L);G0.close();G0=None
                k=C.key(R,token);i=I[y];q=D.get(k);inv=ceil(F(S,p[0]))
                if q is None:
                    H.add(4);q=Stats(S);q.add(i,1,inv);D[k]=q
                else:
                    if i not in q.D:H.add(2)
                    q.add(i,1,inv)
                unknown-=cap[j];done+=1;removed+=a;tests+=b
            except (Refused,WorkRefused,MemoryError,RecursionError) as e:
                reason=str(e) or type(e).__name__;break
            finally:
                if B is not None:B.close()
                if G0 is not None:G0.close()
        U=min(ceiling,unknown+sum(mixture_upper(q,bits)[0] for q in D.values()))
        return dict(upper=U,paid_upper=U-fee_floor,excluded=U-fee_floor<=required,
            frames=N,classified=done,unknown_frames=N-done,complete=done==N,
            proved_classes=len(D),mixed_classes=sum(len(q.D)>1 for q in D.values()),
            largest_class=max((q.n for q in D.values()),default=0),
            strict_vertex_retractions=removed,fold_tests=tests,exact_iso_tests=C.tests,
            proved_merges=C.merged,reason=reason,prior_only=prior_only,query_binding_markers=bind_query,
            consumer='positive existential equality-only Boolean/support readouts (including closed Boolean functions and complete-binding existence); NOT arbitrary count/inequality/recurrence',
            quotient='mutual homomorphism via exact typed one-vertex retractions, then exact iso; not claimed global minimal core')
    finally:C.close();H.close()

