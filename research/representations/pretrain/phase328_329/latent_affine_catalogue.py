"""Exact complete finite affine source-response catalogue.

No new raw acquisition. Group the already observed term functions
once by actual (type,old state,canonical Boolean root). For a fixed
deterministic old trajectory, two assignments have identical source
state partition iff all class bits agree up to a swap within each
(type,old state). This is an exact source-likelihood quotient under
arbitrary proper new heads, NOT future-history/model equivalence.

For a binary appended axis, IDs 2x and 2x+1 ALWAYS same canonical
ULEB width. Transport an arbitrary Head along each source-derived
bit swap (unobserved local states left identity). All proper rows,
default, literal tickets and encoded head length unchanged. With
same other schema and fixed wrapper metadata, shortest nonhead CP
payload therefore dominates source NLL+CP price throughout that
response class. Runtime/generalization costs not presumed equal.
"""
from dataclasses import dataclass
from collections import defaultdict
from itertools import product
from array import array
from sys import byteorder
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from latent_affine_cocycle import materialize

@dataclass(frozen=True)
class Response:
    assignment:tuple
    bits:tuple
    signature:bytes # exact quotient, no digest
    floor_bytes:int
    copied_head_bytes:int
    cp:bytes
    members:int # number of completely materialized feasible assignments in this class

class Observed:
    def __init__(self,C,event_terms=None,*,owner_certified=False,retain_events=True):
        C._ready()
        if owner_certified is not True:raise ValueError("actual complete same source observation extent")
        D=C.D;self.C=C;self.H=Arena(D.L);self.valid=True;self.classes=();self.groups=();self.truth=None;self.route=None;self.event_ids=None
        E=D.events if event_terms is None else event_terms
        if E is None:raise ValueError("actual observed pre-event term IDs required")
        Q={};A=[];n=0
        try:
            if retain_events:
                if array('I').itemsize!=4:raise Refused('actual uint32 source class tape')
                self.H.add(D.expected);self.event_ids=array('I')
            for i in E:
                C.B.charge()
                if not 0<=i<len(D.terms):raise ValueError("actual source term ID")
                k=D.terms[i].type,C.I.colors[i],C.roots[i]
                j=Q.get(k)
                if j is None:
                    if len(A)>=1<<32:raise Refused('actual source class ID width')
                    self.H.add(4);j=len(A);Q[k]=j;A.append(k)
                if self.event_ids is not None:self.event_ids.append(j)
                n+=1
            if n!=D.n or n!=D.expected:raise ValueError("actual whole observed source extent")
            # Defined by exact first actual use, same source order for
            # every point. No sorting/reindexing of full event tape.
            self.classes=tuple(A);self.events=n;P=defaultdict(list)
            self.H.add(len(Q))
            for i,(t,x,r)in enumerate(self.classes):P[t,x].append(i)
            self.groups=tuple(tuple(x)for x in P.values());self.H.add(len(P)+len(Q))
        except BaseException:self.close();raise
    def _ready(self):
        if not self.valid:raise Refused("actual source response catalogue closed")
    def quote(self,max_points):
        self._ready()
        if type(max_points)is not int or max_points<1:raise ValueError("actual complete coefficient point cap")
        m=len(self.C.P.keys);n=1
        for _ in range(m):
            if n>max_points//2:return dict(points=None,reason="actual complete coefficient assignment cap")
            n*=2
        return dict(points=n,classes=len(self.classes),variables=m,reason=None)
    def prepare(self,max_points):
        """Adaptive exact complete-domain truth plane vs direct BDD.
        Actual named retained masks and conservative logical operation
        geometry, not measured runtime. If packed route cannot admit,
        direct exact Boolean function values. No partial probabilistic
        signatures or new full term traversal.
        """
        self._ready()
        if type(max_points)is not int or max_points<1:raise ValueError("actual complete coefficient point cap")
        q=self.quote(max_points);n=q["points"]
        if n is None:raise Refused(q["reason"])
        if self.truth is not None:return dict(q,route=self.route)
        C=self.C;B=C.B;m=len(C.P.keys);H=Arena(C.D.L);R=set()
        try:
            # Only actual source observed root dependency closure.
            S=[r for t,x,r in self.classes];H.add(len(S))
            while S:
                i=S.pop();H.drop(1)
                if i<2 or i in R:continue
                H.add(1);R.add(i);B.charge();_,a,b=B.nodes[i];H.add(2);S.extend((a,b))
            words=(n+63)//64
            # Each BDD node packed bit operation on words vs direct
            # worst-case m tests per actually observed output point.
            direct=n*max(1,m)*len({r for t,x,r in self.classes});packed=(len(R)+m)*max(1,words)+n-1
            q.update(reachable=len(R),packed_quote=packed,direct_quote=direct)
            if C.D.L.bits is not None and n>C.D.L.bits or packed>direct:
                self.route="direct";return dict(q,route=self.route)
            # Current named residency admission for reachable masks
            # and retained class pointers; optional failure is exact
            # direct route rather than excluding coefficients.
            H.add((2+words)*(len(R)+m+2))
            allbits=(1<<n)-1;D={0:0,1:allbits};V=[]
            for k in range(m):
                # alternating 0/1 blocks, no full variable table per
                # assignment. Geometric bit pattern repeated exactly.
                a=1<<k;z=0;b=((1<<a)-1)<<a
                for j in range(0,n,2*a):B.charge();z|=b<<j
                V.append(z)
            for i in sorted(R):
                B.charge(max(1,words));k,a,b=B.nodes[i];v=V[k];D[i]=(D[b]&v)|(D[a]&(allbits^v))
            self.H.add(len(self.classes)*(1+words))
            self.truth=tuple(D[r]for t,x,r in self.classes);self.route="packed"
            return dict(q,route=self.route)
        except Refused as e:
            self.route="direct";return dict(q,route=self.route,packed_refusal=str(e))
        finally:H.close()
    def values(self,v,mask=None):
        self._ready();v=self.C.P.assignment(v)
        if self.truth is not None:
            k=sum(b<<i for i,b in enumerate(v))
            if mask is not None and mask!=k:raise ValueError("actual coefficient point mask")
            self.C.B.charge(len(self.classes));return tuple((z>>k)&1 for z in self.truth)
        D={};Q=[]
        for t,x,r in self.classes:
            self.C.B.charge()
            if r not in D:D[r]=self.C.B.value(r,v)
            Q.append(D[r])
        return tuple(Q)
    def class_states(self,bits,*,global_ids=True):
        """Actual expanded state ID per universal source class.
        `global_ids` concatenates typed local carriers; otherwise
        returned local states require type retained separately.
        """
        if len(bits)!=len(self.classes)or any(type(b)is not int or b not in(0,1)for b in bits):raise ValueError("actual same source class response")
        K=set(self.C.P.types);off=[];n=0
        for i,t in enumerate(self.C.M.types):off.append(n);n+=t.dim*(2 if i in K else 1)
        if global_ids and n>=1<<32:raise Refused("actual complete global expanded state ID width")
        return tuple((off[t]if global_ids else 0)+(2*x+b if t in K else x)for (t,x,r),b in zip(self.classes,bits))
    def event_wire(self):
        self._ready()
        if self.event_ids is None:raise Refused("actual observed class tape not retained")
        if byteorder=="little":return self.event_ids.tobytes()
        A=array('I',self.event_ids);A.byteswap();return A.tobytes()
    def event_colors(self,bits,*,global_ids=True):
        """General exact materialized event color fallback. More
        efficient head solver consumes event_wire ONCE plus per-class
        state map, not this per-point expanded tape.
        """
        self._ready()
        if self.event_ids is None:raise Refused("actual observed class tape not retained")
        Q=self.class_states(bits,global_ids=global_ids);H=Arena(self.C.D.L)
        try:
            H.add(len(self.event_ids));self.C.B.charge(len(self.event_ids));A=array('I',(Q[j]for j in self.event_ids))
            if byteorder!="little":A.byteswap()
            return A.tobytes()
        finally:H.close()
    def key(self,bits):
        if len(bits)!=len(self.classes)or any(type(b)is not int or b not in(0,1)for b in bits):raise ValueError("actual source response bits")
        z=bytearray((len(bits)+7)//8)
        for I in self.groups:
            a=bits[I[0]]
            for i in I:
                if bits[i]!=a:z[i//8]|=1<<(i%8)
        return bytes(z)
    def flips(self,a,b):
        """Explicit actual per-old-state gauge mapping from point a
        to b. Valid source equivalence on ALL observed classes only.
        """
        if self.key(a)!=self.key(b):raise ValueError("different actual source partitions")
        K=set(self.C.P.types);D={}
        for I in self.groups:
            t,x,z=self.classes[I[0]];q=a[I[0]]^b[I[0]]
            if q:
                if t not in K:raise AssertionError("actual singleton auxiliary axis")
                D[t,x]=1
        return D
    def close(self):
        self.valid=False;self.classes=();self.groups=();self.truth=None;self.event_ids=None;self.H.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

def replace_heads(M,H):
    from latent_stack_language import Model
    from latent_model_wrappers import replace_inner
    Z=Model(M.old,M.bank,M.features,M.reset,M.segment_limit,M.types,M.initial,M.prior,tuple(H),M.ops,M.programs,M.rules,M.mode)
    return replace_inner(M,Z)

def minimum_wire(M):
    """Actual mandatory same-operation CP length for arbitrary proper
    heads in THIS codec, no semantic assertion about neutral head law.
    Every encoded Head has default reserve/count and override count;
    each mandatory integer min one byte. Neutral all heads attains it.
    Wrapper nested blob size strictly increases with actual inner size.
    """
    from latent_stack_language import Head,Emission
    return len(replace_heads(M,(Head(Emission(1)),)*len(M.types)).wire())

def transport_heads(O,A,B,head):
    """Given two actual source-equivalent coefficient response bit
    vectors, transfer an arbitrary full proper head bank. The source
    probability law on actual observed events and encoded head size
    are identical. NOT equivalent unobserved trajectory.
    """
    from latent_stack_language import Head
    if len(head)!=len(O.C.M.types):raise ValueError("actual complete typed head bank")
    H=O.flips(A,B);Q=[]
    for t,h in enumerate(head):
        z=Head(h.default,tuple(sorted((i^H.get((t,i//2),0),r)for i,r in h.rows)))
        if len(z.wire())!=len(h.wire()):raise AssertionError("actual binary adjacent state ID code invariance")
        Q.append(z)
    return tuple(Q)

def catalogue(O,records,materialize_records,*,physical_cap=None):
    """Complete finite coefficient domain, exact physical CP offered
    per point, source-gauge grouping with minimum nonhead price.
    A cap/failed materialization is explicit deferred unless exact
    mandatory same-CP head floor already exceeds declared physical cap.
    source NLL+code dominance only; runtime/heldout effects unresolved.
    """
    O._ready();C=O.C;M=C.M;P=C.P
    if type(records)is not int or records<1 or type(materialize_records)is not int or materialize_records<1 or physical_cap is not None and(type(physical_cap)is not int or physical_cap<1):raise ValueError("actual complete coefficient/physical resource caps")
    receipt=O.prepare(records);n=receipt["points"];D={};H=Arena(C.D.L);done=0;settled=0;excluded=0;deferred=0;reason=None;class_count=defaultdict(int)
    try:
        for mask in range(n):
            C.B.charge();v=tuple((mask>>j)&1 for j in range(len(P.keys)));a=O.values(v,mask);k=O.key(a)
            if k not in class_count:H.add(1+len(k))
            class_count[k]+=1
            try:Z,info=materialize(M,P,v,C.D.L,materialize_records)
            except Refused as e:deferred+=1;reason=reason or str(e);continue
            cp=Z.wire();floor=minimum_wire(Z);done+=1
            if physical_cap is not None and floor>physical_cap:excluded+=1;settled+=1;continue
            old=D.get(k);z=Response(v,a,k,floor,len(cp),cp,1 if old is None else old.members+1)
            if old is None:
                H.add(6+len(k)+len(a)+len(cp)+len(v));D[k]=z
            elif (floor,len(cp),cp,v)<(old.floor_bytes,old.copied_head_bytes,old.cp,old.assignment):
                H.add(6+len(k)+len(a)+len(cp)+len(v));H.drop(6+len(k)+len(old.bits)+len(old.cp)+len(old.assignment));D[k]=z
            else:D[k]=Response(old.assignment,old.bits,k,old.floor_bytes,old.copied_head_bytes,old.cp,z.members)
            settled+=1
        return dict(points=n,materialized=done,physical_excluded=excluded,deferred=n-settled,reason=reason,complete=settled==n,source_classes=len(class_count),representatives=tuple(sorted(D.values(),key=lambda z:(z.floor_bytes,z.copied_head_bytes,z.signature,z.assignment))),geometry=receipt,
            scope="exact finite declared source coefficient response classes, cheapest offered same-codec nonhead price; no runtime/future dominance")
    except Refused as e:
        return dict(points=n,materialized=done,physical_excluded=excluded,deferred=n-settled,reason=reason or str(e),complete=False,source_classes=len(class_count),representatives=tuple(sorted(D.values(),key=lambda z:(z.floor_bytes,z.copied_head_bytes,z.signature,z.assignment))),geometry=receipt,
            scope="partial finite source catalogue, unmaterialized points unresolved")
    finally:H.close()

