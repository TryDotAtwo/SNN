"""Teacher-free inverse structural operation offers from chronological raw events.

Source witnesses are earlier actual event y, current observed event x and
actual raw predictive successor z. All typed equal endpoint origins in y/x
are offered, not one chosen matching offset. Learned reusable rewrite
deploys only old graph occurrence and CURRENT bound raw arguments; future
z is TRAIN evidence, never a runtime hidden input or answer label.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import product
from causal_native_package import index
from joint_latent_parse import Refused
from latent_rule_provenance import Arena
from persistent_incidence_memory import Spec
from persistent_incidence_rewrite import Port,Shape,Rule,Test,Rewrite
from persistent_graph_program import Template,Step
from recurrent_raw_context import Event,Offer,append_templates

@dataclass(frozen=True)
class Witness:
    old:Event
    current:Event
    outcome:Event
    links:tuple # actual typed equal (old port,current argument) choices

def _typed(S,e):
    if not isinstance(e,Event):raise ValueError("actual raw chronological event")
    R=S.routes[index(e.route,len(S.routes))]
    if len(e.values)!=len(R.ports)or any(type(w)is not bytes for w in e.values):raise ValueError("actual typed raw event")
    return tuple((p.namespace,w)for p,w in zip(R.ports,e.values))

def adjacent_witnesses(S,frames,L):
    """All earlier *actual* occurrence witnesses sharing typed raw alias
    with current event, successor is next raw event in same frame.
    Arbitrary source-provided chronological witness covers can use
    acquire_witnesses directly; no exclusion of long-range targets.
    """
    for rows in frames:
        # Actual one-frame event references only, no corpus-wide posting.
        A=tuple(rows);T=tuple(_typed(S,e)for e in A);H=Arena(L);P=defaultdict(list)
        try:
            H.add(len(A)+sum(len(v)for v in T))
            for i,x in enumerate(A):
                D=defaultdict(set)
                for j,k in enumerate(T[i]):
                    for old,p in P[k]:
                        L.charge();D[old].add((p,j))
                if i+1<len(A):
                    for old,C in D.items():
                        L.charge(1+len(C));yield Witness(A[old],x,A[i+1],tuple(sorted(C)))
                for j,k in enumerate(T[i]):
                    H.add(1);P[k].append((i,j))
        finally:H.close()

@dataclass(frozen=True)
class Catalog:
    offers:tuple
    complete:bool
    witnesses:int
    distinct_shapes:int
    genuine_coupled:int
    reason:object

def acquire_witnesses(S,witnesses,L,records):
    """Exact finite inverse shape enumeration for admitted raw witnesses.
    Shared physical source support used for priority only; actual graph
    edits may activate differently after earlier merges/deletes, so no
    finite likelihood/quality claim from witness counts. Capped partial
    menu stays unresolved. All source candidate origins retained.
    """
    if type(records)is not int or records<0:raise ValueError("actual operation proposal records")
    A=Arena(L);D=Counter();n=0;reason=None;complete=True;T=append_templates(S);spec=Spec.from_schema(S)
    try:
        for w in witnesses:
            if not isinstance(w,Witness):raise ValueError("actual source operation witness")
            x,y,z=w.old,w.current,w.outcome;X,Y,Z=_typed(S,x),_typed(S,y),_typed(S,z);n+=1
            if any(type(i)is not int or type(j)is not int or not 0<=i<len(X)or not 0<=j<len(Y)or X[i]!=Y[j]for i,j in w.links):raise ValueError("actual causal typed link evidence")
            # Actual equal endpoint origins. No inferred semantic labels.
            P=defaultdict(list)
            for j,k in enumerate(X):P[k].append(Port(0,j))
            for j,k in enumerate(Y):P[k].append(Port(1,j))
            O=tuple(tuple(P[k])for k in Z)
            if any(not x for x in O):continue
            for B in product(*O):
                L.charge(1+len(B));shape=Shape(z.route,tuple(B))
                for i,j in w.links:
                    k=y.route,x.route,i,j,shape
                    L.charge()
                    if k not in D:
                        if len(D)>=records:raise Refused("actual inverse structural shape records")
                        A.add(5+len(B))
                    D[k]+=1
    except Refused as e:complete=False;reason=str(e)
    except BaseException:A.close();raise
    finally:
        if hasattr(witnesses,"close"):witnesses.close()
    # Materialize actual shared operation proposals. Distinct same raw
    # shape syntax dedup in D, descriptors retain true physical link.
    O=[];g=sum(any(p.kind==0 for p in k[-1].ports)and any(p.kind==1 for p in k[-1].ports)for k in D)
    try:
        for (r,old,i,j,s),count in sorted(D.items(),key=lambda a:(-a[1],a[0])):
            coupled=any(p.kind==0 for p in s.ports)and any(p.kind==1 for p in s.ports)
            B=T[r];identity=Shape(old,tuple(Port(0,k)for k in range(len(spec.ports[old]))))
            for keep in (False,True):
                if len(O)>=records:
                    complete=False;reason=reason or "actual inverse materialized offer records";break
                V=((s,1),)if not keep else((identity,1),(s,1))
                R=Rewrite(B.arg_types,(Rule(old,(Test(i,0,j),),tuple(V)),))
                R.check(spec);L.charge(1+len(s.ports));P=Template(B.arg_types,(Step(5,(0,tuple(range(len(B.arg_types))))),)+B.steps)
                O.append(Offer(r,P,R,count,("inverse_extend"if keep else"inverse_replace")+("_coupled"if coupled else"")))
            if len(O)>=records:break
    except Refused as e:complete=False;reason=reason or str(e)
    finally:A.close()
    if len(O)!=2*len(D):complete=False;reason=reason or "actual inverse materialized offer records"
    return Catalog(tuple(O),complete,n,len(D),g,reason)

def acquire(S,frames,L,records):
    return acquire_witnesses(S,adjacent_witnesses(S,frames,L),L,records)

