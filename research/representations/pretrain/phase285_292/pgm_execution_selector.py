"""PGM full-cost selector and source-induced native layout bounds.

No native device implementation or achieved speed claim. Terms named
below are algorithm geometry, not interchangeable wall-time units.
All rates must be actual applicable measured/certified stage intervals.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from joint_ticket_selector import Bound,total,hull,iw,probe_value
from pgm_indexed import tags,limbs
from recurrent_answer_trace import route_laws


def sat_add(a,b,cap):return min(cap+1,a+b)
def sat_mul(a,b,cap):return 0 if not a or not b else cap+1 if a>cap//b else a*b

def statically_total(T):
    """Sufficient no-inactive template certificate, using declared
    types but no invented alias disjointness. All input slots initially
    live. A seal/drop can retire ANY same-type alias; after that
    conservatively mark each such existing slot possibly absent.
    Guard skip does not make an absent-ref branch impossible.
    """
    types=list(T.arg_types);bad=set()
    for s in T.steps:
        if any(r in bad for r in s.refs)or any(r in bad for g in s.guards for r in g.refs):return False
        if s.tag==0:types.append(s.args[0])
        elif s.tag in (3,4):
            t=types[s.args[0]];bad.update(i for i,z in enumerate(types)if z==t)
    return not any(r in bad for r in T.outputs)

def observer_upper(P,occ,typed,vertices,cap):
    v=1;bound=set()
    for e in P.edges:
        v=sat_mul(v,occ,cap);bound.update(i for j,i in e.links)
    for i,t in enumerate(P.types):
        if i not in bound:v=sat_mul(v,vertices if t is None else typed[t],cap)
    return v

def frame_geometry(K,frame,*,prior_only=False,capacity,readouts=()):
    """Declared native direct flat-record route. capacity is actual
    integer/count report ceiling chosen by the caller (e.g. maximum
    representable counter or actual physical row admission); sat(cap+1)
    means unknown larger, never truncation of semantic state.
    """
    if type(capacity)is not int or not 1<=capacity<1<<64:raise ValueError("actual checked-u64 native quote cap")
    P=K.program;R=frame.events[:frame.prior_n]if prior_only else frame.events
    vertices=0;typed=Counter();slots=0;rows=0;occ=0;peak_rows=0;peak_occ=0;unsafe=0;workouts=[]
    max_ar=max(map(len,P.spec.ports),default=0)
    work_cap=capacity
    for r,a in R:
        T=P.templates[K.routes[r]]
        # Raw address may have retired between observations. Count all
        # actual argument occurrences, not just distinct raw strings.
        for t in T.arg_types:
            vertices+=1;slots+=1;typed[t]+=1
        slots+=T.fresh_count
        if not statically_total(T):unsafe+=1
        for s in T.steps:
            for g in s.guards:workouts.append(observer_upper(P.patterns[g.observer],occ,typed,vertices,work_cap))
            if s.tag==0:vertices+=1;typed[s.args[0]]+=1
            elif s.tag==1:
                c=s.args[2];rows=sat_add(rows,int(bool(c)),capacity);occ=sat_add(occ,c,capacity)
            elif s.tag==5:
                A=P.rewrites[s.args[0]]
                # A skipped guard or inactive transaction may leave
                # pre-state unchanged; maximum includes multiplier1.
                nr=max((1,*(len(q.outputs)for q in A.rules)))
                no=max((1,*(sum(c for z,c in q.outputs)for q in A.rules)))
                rows=sat_mul(rows,nr,capacity);occ=sat_mul(occ,no,capacity)
            # No other instruction increases weighted edge total.
            # A typed Cartesian *upper* (not allocation, not required
            # execution) gives a second bound on distinct row count.
            if s.tag in (1,5):
                d=0
                for route in P.spec.ports:
                    k=1
                    for t in route:k=sat_mul(k,typed[t],capacity)
                    d=sat_add(d,k,capacity)
                rows=min(rows,d,occ)
            peak_rows=max(peak_rows,rows);peak_occ=max(peak_occ,occ)
    O=tuple(observer_upper(P.patterns[r.pattern],occ,typed,vertices,work_cap)for r in readouts)
    guard_upper=max(workouts,default=0);obs_upper=max(O,default=0)
    # On a fixed modulus all observations fit q-1, but raw direct
    # occurrence counts still need independent exact width. A physical
    # residue quotient (only fixed observer contract) can change this.
    w=iw(max(0,slots,vertices,len(frame.keys))) # reserved absent sentinel
    tw=iw(max(typed,default=0)) # namespace label payload
    rw=iw(max(0,len(P.spec.ports)-1))
    count_bytes=8
    # Explicit proposed packed fixed maxarity rows, no alignment claim:
    # two edge banks during simultaneous rewrite, one additional backup
    # for a possible semantic-inactive transaction. Other layouts may
    # have much lower actual peak (e.g. sparse journal).
    edge_row_bytes=rw+w*max_ar+count_bytes
    vertex_bytes=vertices*(tw+w+1)
    live_bytes=slots*w;key_bytes=len(frame.keys)*w
    saturated=peak_rows>capacity
    graph_bytes=None if saturated else vertex_bytes+live_bytes+key_bytes+peak_rows*edge_row_bytes
    scratch_rows=peak_rows*(2+int(bool(unsafe))) # total banks
    lane_bytes=None if saturated else vertex_bytes*(1+int(bool(unsafe)))+live_bytes*(1+int(bool(unsafe)))+key_bytes*(1+int(bool(unsafe)))+scratch_rows*edge_row_bytes
    return dict(events=len(R),vertices_upper=vertices,public_slots_upper=slots,typed_birth_upper=tuple(sorted(typed.items())),rows_upper=None if saturated else peak_rows,row_bound_saturated=saturated,
        occurrence_upper=None if peak_occ>capacity else peak_occ,unsafe_template_events=unsafe,observer_count_upper=None if obs_upper>capacity else obs_upper,guard_count_upper=None if guard_upper>capacity else guard_upper,
        count_upper_saturated=peak_occ>capacity or guard_upper>capacity or obs_upper>capacity,
        actual_index_bytes=w,edge_record_bytes=edge_row_bytes,graph_payload_upper=graph_bytes,
        declared_flat_lane_payload_upper=lane_bytes,physical_scratch_upper=None,complete_device_peak=None,
        scope="specified flat route; row/occurrence/observer bounds not universal payload lower")

def dependency_geometry(q,changed):
    """Exact baseline packet geometry, certain clean prefix and forced
    dirty route events. After first edit no probabilistic dirty fraction
    is assumed. Actual execution records the larger reuse if certified.
    """
    R=q.R;first=next((i for i,(r,a)in enumerate(R)if r in changed),len(R))
    forced=sum(r in changed for r,a in R);N=len(R)
    deps=sum(len(p.dependency.points)+len(p.dependency.ranges) for (r,a),p in zip(R,q.patches) if r not in changed)if forced else 0
    def patch_cost(p):
        # Exact named store read/put visits of the current implementation
        # for this baseline patch (old values verified); Python overhead
        # and variable integer byte hashing are separate.
        return sum(2+len(tags(k,a)if a is not None else ())+len(tags(k,b)if b is not None else ())for k,a,b in p.changes)
    guaranteed=sum(patch_cost(p)for p in q.patches[:first])if forced else 0
    possible=sum(patch_cost(p)for (r,a),p in zip(R,q.patches)if r not in changed)if forced else 0
    return dict(events=N,forced_dirty=forced,dirty_upper=N-first,guaranteed_clean=first,
        dependency_point_range_tests=deps,patch_visits_lower=guaranteed,patch_visits_upper=possible,
        baseline_named_cells=q.A.n,stored_patch_slots=sum(len(p.changes)for p in q.patches),
        deterministic_unchanged_frame=not forced,history_payload_scope="actual retained baseline")

@dataclass(frozen=True)
class Offer:
    name:str
    identity:object
    success:tuple # full extra cost bounds including all preparation
    failures:tuple # each FULL failed attempt + exact fallback cost tuple
    peak_cells:object
    peak_bytes:object
    implemented:bool=True
    quality_ready:bool=True
    complete:bool=True
    def cost(self):return hull((total(self.success),*(total(x)for x in self.failures)))

def choose(identity,offers,*,cells,physical,seconds,reference="owner",regret=False):
    if min(cells,physical,seconds)<0:raise ValueError("actual resource remainder")
    good=[];excluded={}
    for z in offers:
        if z.identity is not identity or not z.complete:excluded[z.name]="different/incomplete exact output contract";continue
        if not z.implemented or not z.quality_ready:excluded[z.name]="unimplemented or actual quality gate";continue
        if z.peak_cells is None or z.peak_bytes is None:excluded[z.name]="unknown capacity";continue
        if z.peak_cells>cells or z.peak_bytes>physical:excluded[z.name]="actual resource refusal";continue
        c=z.cost()
        if c.lo>seconds:excluded[z.name]="complete lower exceeds wall";continue
        good.append((z,c))
    safe=[(z,c)for z,c in good if c.hi is not None and c.hi<=seconds]
    for z,c in safe:
        if all(z is q or c.hi<d.lo for q,d in good):return dict(route=z.name,reason="robust strict full-cost dominance",excluded=excluded)
    if len(safe)==1:return dict(route=safe[0][0].name,reason="sole certified upper within remaining wall",excluded=excluded)
    if regret and safe:
        g=min((F(0)if len(good)==1 else max(F(0),c.hi-min(d.lo for q,d in good if q is not z)),z.name)for z,c in safe)
        return dict(route=g[1],reason="rectangular worst-case full-cost regret",regret_upper=g[0],excluded=excluded)
    for z,c in good:
        if z.name==reference:return dict(route=z.name,reason="unresolved; existing exact reference",excluded=excluded)
    return dict(route=None,reason="unresolved no eligible reference",excluded=excluded)

def proposed_gpu(geometry,D,*,tasks,source_bytes,model_bytes,result_bytes,other_device=0,runtime_scratch=None,source_resident=False,sync=False,visit_lower=0):
    """Independent frame/candidate lanes only. For one synchronous tile,
    declared full buffers uploaded then actual compute then readback.
    If phases may overlap, only max applicable lower. No tensor FLOPS.
    D actual Device rate upper interface from joint_ticket_selector.
    """
    if any(type(x)is not int or x<0 for x in (tasks,source_bytes,model_bytes,result_bytes,other_device,visit_lower)):raise ValueError("actual proposed geometry")
    if tasks==0:return dict(implemented=False,known_payload=0,physical_lower=F(0),upper=None)
    lane=geometry["declared_flat_lane_payload_upper"]
    if lane is None:return dict(implemented=False,geometry_unresolved=True,upper=None)
    known=other_device+source_bytes+model_bytes+result_bytes+tasks*lane
    upload=model_bytes+(0 if source_resident else source_bytes)
    u=F(0)if D.h2d_hi is None else F(upload)/D.h2d_hi
    v=F(0)if D.d2h_hi is None else F(result_bytes)/D.d2h_hi
    a=F(0)if D.integer_visit_hi is None else F(visit_lower)/D.integer_visit_hi
    a=max(a,F(0)if D.launch_lower is None else D.launch_lower)
    # known uses an UPPER workspace offer, not unavoidable bytes.
    peak=None if runtime_scratch is None else known+runtime_scratch
    return dict(implemented=False,declared_flat_payload_upper=known,complete_peak_upper=peak,
        guaranteed_fit=None if peak is None else peak<=D.bytes,
        physical_lower=u+a+v if sync else max(u,a,v),upper=None,
        quality_gate_required=True,note="only for specified full-buffer task tile, no universal GPU lower")

