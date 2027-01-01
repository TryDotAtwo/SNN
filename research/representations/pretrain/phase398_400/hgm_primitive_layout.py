"""Physical exact payload and execution geometry for primitive rows.

No source load/run. Packed columns retain one strict edge table;
Full rows store terminal,total,strictID,strictScale only. Dynamic
append is safe at unchanged widths; widening/repacking is an explicit
same-law resource offer. Native/GPU arithmetic implementation and
actual measured costs are separate, not inferred from geometry.
"""
from dataclasses import dataclass
from collections import Counter
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from hgm_primitive_frontier import OLD,RAW,LIT,ATOM,STOP

def width(x):
    if type(x)is not int or x<0:raise ValueError("actual unsigned extent")
    for w in(1,2,4,8):
        if x<1<<(8*w):return w
    return None

def _limb(x):return max(1,(x.bit_length()+7)//8)
def _product(*x):
    z=1
    for n in x:z*=n
    return z

@dataclass(frozen=True)
class Shape:
    full:int
    strict:int
    edges:int
    full_id:object
    strict_id:object
    offset:object
    ticket:object
    root_ticket:object
    root_count:int
    payload:object
    logical_full_edges:int

def shape(P,roots=()):
    P.check();L=P.L;F=len(P.full);S=len(P.strict);E=0;m=0;logical=0;rm=0;nr=0
    for X in P.full:
        L.charge();m=max(m,X.terminal,X.total,X.strict_scale);logical+=len(P.strict[X.strict].edges)
    for X in P.strict:
        L.charge();m=max(m,X.total);E+=len(X.edges)
        for b,c,k in X.edges:L.charge();m=max(m,k)
    for h in roots:
        L.charge();P._handle(h);rm=max(rm,h[1]);nr+=1
    f,s,o,c,r=width(F-1),width(S-1),width(E),width(m),width(rm)
    z=None if None in(f,s,o,c,r)else F*(3*c+s)+S*c+(S+1)*o+E*(1+f+c)+nr*(f+r)
    return Shape(F,S,E,f,s,o,c,r,nr,z,logical)

@dataclass(frozen=True)
class Packet:
    """Immutable exact named little-endian payload columns, no ctx IDs
    or row keys duplicated. Offsets include final sentinel. Actual
    immutable owner Pool/extent retained only as binding."""
    binding:object
    shape:Shape
    columns:tuple
    def bytes(self):return sum(map(len,self.columns))

def pack(P,roots,*,owner_certified=False):
    if owner_certified is not True:raise ValueError("actual immutable class/root packet")
    roots=tuple(roots);G=shape(P,roots);L=P.L
    if G.payload is None:raise Refused("actual uint64 fixed-width packed trie unavailable")
    H=Arena(L)
    try:
        H.add((2*G.payload+7)//8+2*len(roots))
        def col(X,w):
            O=bytearray()
            for n in X:
                L.charge()
                if not 0<=n<1<<(8*w):raise ArithmeticError("actual packed column width")
                O.extend(n.to_bytes(w,"little"))
            return bytes(O)
        F=P.full;S=P.strict;C=G.ticket
        O=(col((x.terminal for x in F),C),col((x.total for x in F),C),
           col((x.strict for x in F),G.strict_id),col((x.strict_scale for x in F),C),
           col((x.total for x in S),C))
        def offsets():
            i=0;yield i
            for x in S:i+=len(x.edges);yield i
        R=(col(offsets(),G.offset),col((b for x in S for b,c,k in x.edges),1),
           col((c for x in S for b,c,k in x.edges),G.full_id),
           col((k for x in S for b,c,k in x.edges),C),
           col((i for i,k in roots),G.full_id),col((k for i,k in roots),G.root_ticket))
        Q=Packet((P,P.generation,G.full,G.strict,roots),G,O+R)
        if Q.bytes()!=G.payload:raise ArithmeticError("actual packed class payload extent")
        return Q
    finally:H.close()

def ready_geometry(E):
    """Actual current frozen ready support, exact Fraction payload
    and candidate fixed-width-box payload, not physical heap/RSS."""
    E.check();C=E.C;P=E.P;L=E.L;D=Counter();edge=degree=target=limbs=keybytes=0
    d=width(len(C.nodes)-1);w=width(max(0,len(E.words)-1))
    p=width(max((len(v)for v in E.words),default=0));s=width(len(P.strict)-1)
    if None in(d,w,p,s):raise Refused("actual bounded native continuation IDs unavailable")
    for k,q in E.V.D.items():
        L.charge();t=k[0];D[t]+=1;limbs+=_limb(q.numerator)+_limb(q.denominator)
        if t==RAW:keybytes+=d
        elif t==LIT:keybytes+=w+p+d
        elif t==ATOM:
            keybytes+=d+s;n=len(P.strict[k[2]].edges);edge+=n;degree=max(degree,n)
            target+=max(1,n.bit_length()) # binary search comparisons upper
    # Per-kind group headers/offset sentinel; exact named proposal.
    N=len(E.V.D);row_slots=2+len(C.nodes) # OLD/STOP + one RAW per continuation
    lit=set()
    H=Arena(L)
    try:
        for i,X in enumerate(C.nodes):
            L.charge()
            if X.kind==1:
                key=(X.value,X.dest[0])
                if key not in lit:H.add(2);lit.add(key)
        # Outer delimiters can add literal continuation back to root.
        a,B=E.B.end()
        for v,q in B:
            key=(v,C.root)
            if key not in lit:H.add(2);lit.add(key)
        row_slots+=sum(len(v)for v,dst in lit)+len(C.nodes)*max(0,len(P.strict)-1)
    finally:H.close()
    return dict(ready=N,kind_counts=dict(D),atom_strict_edges=edge,max_atom_degree=degree,
        target_atom_binary_compare_upper=target,mandatory_ready_scan=N,
        full_row_forced_atom_terms=edge,full_row_alphabet=257,
        exact_fraction_limb_payload=limbs,packed_ready_key_payload=keybytes,
        r64_sparse_ready_payload=keybytes+32*N+5*8,
        r64_dense_cartesian_ready_offer_bytes=32*row_slots,
        dense_slots_upper=row_slots,epsilon_gate_vector_bytes=32*len(C.nodes),
        scope="declared explicit packed groups/dense product; not universal state lower")

def ppm_csr_geometry(contexts,native_records,max_symbol_count_bits,*,totals=False,total_count_bits=None):
    """One exact immutable recovered PPM logical context CSR offer.
    BFS child order makes each edge rank+1 the child context ID.
    The semantic admission cap is still native cap//12 records, not
    the compressed physical byte extent. Dynamic overlay/repack price
    and actual PPM parser/metadata are separate."""
    if any(type(x)is not int or x<1 for x in(contexts,native_records,max_symbol_count_bits)):
        raise ValueError("actual positive PPM source receipt")
    E=contexts-1;R=native_records-2-2*E
    if R<0:raise ValueError("actual native context/symbol record relation")
    a,b,c=width(E),width(R),width((1<<max_symbol_count_bits)-1)
    if totals:
        if type(total_count_bits)is not int or total_count_bits<1:raise ValueError("actual total count width receipt")
        d=width((1<<total_count_bits)-1)
    else:d=0
    z=None if None in(a,b,c,d)else (contexts+1)*(a+b)+E+R*(1+c)+contexts*d
    return dict(contexts=contexts,context_edges=E,symbol_entries=R,
        child_offset_bytes=a,symbol_offset_bytes=b,symbol_count_bytes=c,total_bytes_each=d,
        immutable_payload=z,native_record_payload=12*native_records,
        scope="actual decoded finite CSR payload; no live overlay/history/allocator or runtime claim")

def gpu_offer(G,*,streams,registers_per_thread=None,threads_per_block=None,registers_per_sm=None,
              compiler_certified=False,device_state_resident=False):
    if type(streams)is not int or streams<1:raise ValueError("actual independent causal streams")
    if compiler_certified:
        if any(type(x)is not int or x<=0 for x in(registers_per_thread,threads_per_block,registers_per_sm)):
            raise ValueError("actual GPU compiler/target receipt")
        blocks=registers_per_sm//(registers_per_thread*threads_per_block)
    else:blocks=None
    return dict(implemented=False,streams=streams,register_blocks_upper=blocks,
        per_stream_ready_scan=G["mandatory_ready_scan"],
        per_stream_target_atom_compare_upper=G["target_atom_binary_compare_upper"],
        per_stream_sparse_ready_payload=G["r64_sparse_ready_payload"],
        sequence_time_parallelism=False,device_state_resident=device_state_resident,
        decision="deferred: actual full model/device resident writer and verified directed kernel required",
        achieved_throughput=None,
        scope="warp per independent ready-state/PPM stream or block segmented reductions; no hardware speed")

def choose(request,offers,caps,*,incumbent,regret=False):
    from prefix_full_cost import choose as C
    return C(request,offers,caps,incumbent=incumbent,regret=regret)

