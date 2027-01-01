"""Exact source admission for arbitrary offered direct append contexts.

One input-only causal feature clock, actual positive target/total tables
per offered conjunction, directed all-rate G/C. Same portable RGP1
append-model law, not a new family or unpriced proxy. No source IO.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from raw_graph_language import Feature,Clock,append_model,GateAccumulator,minimum_bytes,STOP,base_jml
from learned_span_operations import SpanBank
from jmr_online import PPMConfig
from phase194_joint_local import read_jml
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from rooted_pattern_contract import Ring
from causal_native_package import u
from predictive_state_operations import ticks
from types import SimpleNamespace

@dataclass(frozen=True)
class Group:
    features:tuple
    phases:int=3
    def __post_init__(self):
        if type(self.features)is not tuple or tuple(sorted(set(self.features)))!=self.features or any(type(i)is not int or i<0 for i in self.features)or type(self.phases)is not int or self.phases not in(1,2,3):raise ValueError("actual offered typed context conjunction")

def restrict(features,group):
    A=tuple(features);D=set(group.features);Q=list(D)
    for i in Q:
        f=A[i]
        if f.tag==7:
            for j in f.args[1]:
                if j not in D:D.add(j);Q.append(j)
    J=tuple(sorted(D));I={j:i for i,j in enumerate(J)};F0=[]
    for j in J:
        f=A[j]
        if f.tag==7:f=Feature(f.namespace,7,(f.args[0],tuple(I[i]for i in f.args[1])))
        F0.append(f)
    return tuple(F0),tuple(I[i]for i in group.features)

def physical(old,bank,features,group,rate,*,reset,segment_limit):
    A,J=restrict(features,group)
    # A body-free retained feature program never reads the semantic
    # segment body cap; use exact smaller physical inactive parameter.
    cap=segment_limit if any(f.tag in (1,2,3)for f in A)else 0
    return append_model(old,bank,A,((J,1,group.phases),),rate,reset=reset,segment_limit=cap)

def primitive_features(old,*,L=None,records=None):
    """Finite initial *offers* from actual existing model geometry.
    Every old PPM suffix depth is a matched direct control, not a cap on
    learned memory. All existing capture slot positions and latest
    completed-segment raw/template/delimiter; actual phase and two
    causal positions. Further arbitrary ages/operations/groups admitted.
    """
    p,_,A=read_jml(base_jml(old));G=A.G;d=PPMConfig.read(p).depth;F0=[]
    extent=d+1+6+max((len(q.namespaces)for q in G.templates),default=0)
    if records is not None and (type(records)is not int or records<0 or extent>records):raise Refused("actual primitive offer record capacity")
    if L is not None:L.charge(extent)
    def add(t,a=()):F0.append(Feature(len(F0),t,a))
    for k in range(d+1):add(0,(k,))
    add(5);add(8);add(6)
    for t in (1,3,4):add(t,(0,))
    for j in range(max((len(q.namespaces)for q in G.templates),default=0)):add(2,(0,j))
    return SpanBank(G),tuple(F0)

class Table:
    def __init__(self,L):self.L=L;self.rows={};self.total={};self.A=Arena(L);self.edge_rows=0;self.count_bytes=0
    def pair(self,k,y):
        if k is None:return 0,0
        D=self.rows.get(k)
        return (0,0)if D is None else (D.get(y,0),self.total[k])
    def commit(self,k,y):
        if k is None:return
        D=self.rows.get(k);R=Ring(self.L)
        if D is None:
            self.A.add(3+sum(1+len(w)for w in k));D={};self.rows[k]=D;self.total[k]=0
        h=D.get(y,0);z=R.add(h,1);n=self.total[k];v=R.add(n,1)
        self.A.add((2 if not h else 0)+max(0,(z.bit_length()+7)//8-(h.bit_length()+7)//8)+max(0,(v.bit_length()+7)//8-(n.bit_length()+7)//8))
        if not h:self.edge_rows+=1
        self.count_bytes+=max(1,(z.bit_length()+6)//7)-(max(1,(h.bit_length()+6)//7)if h else 0)
        D[y]=z;self.total[k]=v
    def reset(self):self.rows.clear();self.total.clear();self.A.close();self.edge_rows=0;self.count_bytes=0

def support_key(V,g,phase):
    if not g.phases>>phase&1:return None
    k=tuple(V[i]for i in g.features)
    return None if any(w is None for w in k)else k

def run(old,bank,features,groups,fields,old_mass_iter,L,bits,*,reset,segment_limit,owner_certified=False,refinement_upper=False):
    """Complete same-source panel (arbitrary finite offers), one actual
    feature evaluation/event, no old replay. Retains only direct
    sufficient count tables; final physical decoded Engine replay for
    any strict witness is independent authority, no trained-state claim.
    """
    if owner_certified is not True:raise ValueError("actual immutable source/old target packet")
    F0=tuple(features);G0=tuple(groups)
    if not G0 or len(set(G0))!=len(G0)or any(not isinstance(g,Group)or any(i>=len(F0)for i in g.features)for g in G0):raise ValueError("actual complete offered group bank")
    # Validate union feature program and exact actual old grammar using
    # the same physical constructor, but this is not a candidate price.
    U0=tuple(sorted({i for g in G0 for i in g.features}));CV,J=restrict(F0,Group(U0));I0=dict(zip(U0,J))
    GU=tuple(Group(tuple(I0[i]for i in g.features),g.phases)for g in G0)
    M=append_model(old,bank,CV,(((),1,3),),F(1,2),reset=reset,segment_limit=segment_limit)
    C=Clock(M,L);A=tuple(GateAccumulator(bits,L)for _ in G0);T=tuple(Table(L)for _ in G0);U=[0]*len(G0);matches=[0]*len(G0);alive=[True]*len(G0);why=[None]*len(G0);n=0;olditer=iter(old_mass_iter);complete=False;reason=None
    # Every actual candidate priced only with its own used feature
    # dependency closure, not all union features used for execution.
    def dropped(j,e):
        # Only independent named retention/limb refusal can release a
        # group and let other same-source candidates continue. A shared
        # work/deadline refusal is not an independent negative result.
        q=str(e)
        if q not in ("retained vector cells","actual moment accumulator integer width","actual miss accumulator width","actual binding count sum limb cap","actual binding count limb cap"):
            raise e
        alive[j]=False;why[j]=q;T[j].reset()
    try:
        prices=tuple(minimum_bytes(physical(old,bank,F0,g,F(1,2),reset=reset,segment_limit=segment_limit))for g in G0)
        try:
            for i,ab in enumerate(fields):
                if len(ab)!=2:raise ValueError("actual alternating source")
                for j,w in enumerate(ab):
                    p=next(olditer,None)
                    if p is None or p[:2]!=(i,j)or len(p[2])!=len(w)+1 or type(w)is not bytes:raise ValueError("actual complete same old source geometry")
                    for k in range(len(w)+1):
                        if C.phase!=j:raise ValueError("actual causal field phase")
                        if not any(alive):raise Refused("no remaining admitted group")
                        y=w[k]if k<len(w)else STOP;B=tuple(map(F,p[2][k]))
                        if len(B)!=2 or not 0<B[0]<=B[1]<=1:raise ValueError("actual positive old target bound")
                        V=C.features();H=tuple(support_key(V,g,j)if ok else None for g,ok in zip(GU,alive));pairs=tuple(t.pair(a,y)for t,a in zip(T,H))
                        z=None
                        for l,((h,m),a)in enumerate(zip(pairs,A)):
                            if not alive[l]:continue
                            try:
                                L.charge(1+len(G0[l].features));a.add(B,h,m)
                                if h:
                                    matches[l]+=1
                                    # Any conjunctive refinement with SAME
                                    # write/reset/phase schedule has no
                                    # positive hit without parent hit.
                                    if refinement_upper:
                                        if z is None:z=ticks(1/B[0],bits)[1]
                                        U[l]+=z
                            except Refused as e:dropped(l,e)
                        for l,(t,a)in enumerate(zip(T,H)):
                            if not alive[l]:continue
                            try:t.commit(a,y)
                            except Refused as e:dropped(l,e)
                        if C.commit(y):
                            for t in T:t.reset()
                        n+=1
            if next(olditer,None)is not None:raise ValueError("actual complete old packet extent")
            complete=True
        except Refused as e:reason=str(e)
        rows=[]
        for l,(g,a,p,h,u,t)in enumerate(zip(G0,A,prices,matches,U,T)):
            q=dict(group=g,complete=complete and alive[l],processed_events=a.events,minimum_cp_bytes=p,
                   minimum_fee_bits=8*(p-len(old)),hit_support=h,retained_contexts=len(t.rows),retained_table_cells=t.A.n,
                   distinct_final_edges=t.edge_rows,RGI1_edge_payload_lower_bytes=t.edge_rows*(2+len(g.features))+t.count_bytes)
            if q["complete"]:q.update(moments=a.finish(),refinement_raw_upper_ticks=u if refinement_upper else None)
            else:q["reason"]=why[l]or reason
            rows.append(q)
        return dict(complete=complete and all(alive),source_complete=complete,events=n,fields=C.fields,
                    reason=reason,groups=tuple(rows),limits=L.receipt())
    finally:
        for t in T:t.reset()
        C.close()

def gate_choice(old,bank,features,group,row,bits,*,reset,segment_limit,incumbent=0,admit=None):
    """Existing generic all-rate bound/strict gate proposal. No claimed
    result before independent actual decoded replay of a positive witness.
    """
    from proper_gate_gc import choose_gate
    if row["group"]!=group or not row.get("complete"):raise ValueError("actual complete same offered typed context")
    def encode(b,a):return physical(old,bank,features,group,F(a,a+b),reset=reset,segment_limit=segment_limit).wire()
    return choose_gate(row["moments"],encode,old_bytes=len(old),minimum_cp_bytes=row["minimum_cp_bytes"],bits=bits,expected_events=row["moments"].events,incumbent=incumbent,admit=admit)

