"""One source-only cross architecture structural equivalence control.
Existing constructed grammar/guard, no body/old CP. Covers unknown
rational character and genuine incompatible equation."""
from fractions import Fraction as F
from time import perf_counter
import json
from phase75_sync_grammar import Rule,Model
from phase75_sync_inside import WeightedModel
from phase75_root_type_guard import GuardedModel
from typed_interface_bank import Shape
from typed_interface_deploy import TypedModel
from edge_interface_kernel import relation_from_guard,row_factor,slot_order
from edge_interface_deploy import EdgeModel
from typed_tree_equivalence import Machine,close,literal_counts,Work
from typed_tree_character import discover,Multiplicative
def summary(r):
    x={k:v for k,v in r.items()if k not in ('basis_vectors','term_wire','certificate','witness')}
    if 'term_wire'in r:x['term_wire_bytes']=len(r['term_wire'])
    if 'basis_vectors'in r:
        from latent_capture_factor import pq
        x['basis_scalar_wire_payload']=sum(len(pq(F(v)))for z in r['basis_vectors']for v in z)
    if 'certificate'in r:x['certificate']=summary(r['certificate'])
    if 'witness'in r:x['witness']=summary(r['witness'])
    return x
def run():
    t0=perf_counter()
    rules=tuple(sorted((Rule((b"x",),(b"a",)),Rule((b"x",),(b"b",)),Rule((b"xx",),(b"c",)),
        Rule((b"(",0,b")"),(0,0)),Rule((b"[",0,1,2,b"]"),(2,b"|",0,1,2)),
        Rule((b"{",*range(7),b"}"),(6,b".",0,3,6))),key=Rule.wire))
    G=Model(b'UNIFORM257',b'\n',tuple(r.wire()for r in rules),(1,1));n=len(rules);arity=tuple(r.arity for r in rules)
    M=WeightedModel(G,tuple(1+(r%2)for r in range(n)));slots=slot_order(arity)
    D={s:tuple(j for j in range(n)if j%3==1-(i%2))for i,s in enumerate(slots)}
    R=relation_from_guard(GuardedModel(M,D));E=EdgeModel(M,row_factor(R,n))
    # Arbitrary guard encoded by list suffix states. Root type = rule
    # ID; state suffix is actual sequence of remaining numeric slot
    # rows. Share all equal suffix sequences. No label fitting.
    S={()};seq=[];i=0
    for m in arity:
        q=R[i:i+m];i+=m;seq.append(q);S.update(q[j:]for j in range(m))
    S=tuple(sorted(S));at={v:i for i,v in enumerate(S)};d=len(S)
    sh=Shape(n,d,arity);W=[(1,)*n,tuple(int(not s)for s in S)]
    for s in S:
        v=[0]*(n*d)
        if s:
            j=at[s[1:]]
            for u,w in enumerate(s[0]):v[u*d+j]=int(w)
        W.append(tuple(v))
    for r,s in enumerate(seq):
        for j in range(n):W.append(tuple(M.weights[r]if j==r and q==at[s]else 0 for q in range(d)))
    T=TypedModel(G,sh,tuple(W));A=Machine.typed(T);B=Machine.edge(E);checks=0
    c=close(A,B);assert c['status']=='equal_tree_weights';checks+=1
    # Unknown source character: exact byte potentials applied to all
    # input literal occurrences. Same conditional law; individual
    # delimiter scales need not identifiable if always cooccur.
    w=tuple(v*2**literal_counts(r).get(ord('x'),0)*3**literal_counts(r).get(ord('['),0)for r,v in zip(rules,M.weights))
    B1=Machine.edge(EdgeModel(WeightedModel(G,w),E.net));p=discover(A,B1)
    assert p['status']=='equal_character_tree_weights';checks+=1
    # One leaf weight change with another leaf of same raw input gives
    # contradictory character row, exact structural non-equivalence.
    w=list(w);j=next(i for i,r in enumerate(rules)if r.Y==(b'a',));w[j]*=2
    B2=Machine.edge(EdgeModel(WeightedModel(G,tuple(w)),E.net));q=discover(A,B2)
    assert q['status']=='no_rational_character';checks+=1
    # Rational multiplicative solver gcd/perfect-root branch necessary
    # independently of any grammar/finite observation.
    X=Multiplicative(2);z=X.add((2,4),F(4));assert z['consistent']and z['gcd']==2
    assert X.lam[0]**2*X.lam[1]**4==4;checks+=1
    z=X.add((1,0),F(2));assert z['consistent']and X.lam[0]==2 and X.lam[0]**2*X.lam[1]**4==4;checks+=1
    X=Multiplicative(2);z=X.add((2,4),F(2));assert not z['consistent']and z['reason']=='no exact positive rational root';checks+=1
    # Explicit refusal retains unknown, not structural difference.
    z=close(A,B,work=Work(max_pairs=0));assert z['status']=='refused';checks+=1
    print(json.dumps(dict(checks=checks,typed_cp_bytes=len(T.wire()),edge_cp_bytes=len(E.wire()),
        typed_type_lanes=A.k,edge_type_lanes=B.k,list_states=d,exact=summary(c),character=summary(p),
        negative=summary(q),seconds=perf_counter()-t0),default=str))
if __name__=='__main__':run()
