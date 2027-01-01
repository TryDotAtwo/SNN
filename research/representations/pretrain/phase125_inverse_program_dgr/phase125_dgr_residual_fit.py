"""Root-only actual source driver. Frozen strong DGR + inverse causal
program proposal; no source run in this code construction."""
from time import perf_counter
START=perf_counter()
from pathlib import Path
from hashlib import sha256
import argparse,math,json
from predictive_state_operations_cli import limit_as,load_source,atomic,atomic_json,nowusage

class Relative:
    def __init__(self,V,a,b):self.V=V;self.a=a;self.b=b;self.z=int(V[a])
    def __len__(self):return self.b-self.a+1
    def __getitem__(self,i):
        if i<0:i+=len(self)
        if not 0<=i<len(self):raise IndexError(i)
        return int(self.V[self.a+i])-self.z
class Prefix:
    """Zero-copy actual certified global directed prefix view per doc."""
    def __init__(self,packet,bits):
        packet.require_complete(prefix=True)
        if packet.bits!=bits:raise ValueError('same actual packet prefix precision')
        self.packet=packet;self.bits=bits;V=packet.upper_prefix
        if len(V)!=packet.N+1:raise ValueError('actual complete prefix extent')
        self.docs=tuple(Relative(V,a,b)for a,b in zip(packet.offsets,packet.offsets[1:]))
class Count:
    def __init__(self,n):self.n=n
    def __len__(self):return self.n

def transferred(paths,S):
    from pst_structured_memory_model import Model as MOP
    from role_binder_program import Route,Model as RBP
    for p in paths:
        z=Path(p).read_bytes()
        if z.startswith(b'MOP1'):
            M=MOP.read(z);b=M.body;r=Route.from_body(b,False);roots=(b.expr,)
        elif z.startswith(b'RBP1'):
            M=RBP.read(z);x=M.S.route;r=Route(x.guard,x.key,x.writer,None,x.trigger);roots=()if x.default is None else(x.default,)
        elif z.startswith(b'RLT1')or z.startswith(b'XCL1'):raise ValueError('actual transferable single RBP/MOP route required')
        else:r=Route.read(z);roots=()if r.default is None else(r.default,);r=Route(r.guard,r.key,r.writer,None,r.trigger)
        yield r,None,roots,'actual transferred causal route code'

def routes_default(S,W,postings,cp_cap,limit,keyed):
    from collections import Counter
    from mop_guard_admission import catalog,Syntax
    from pst_structured_memory_fit import minimum_fee
    from role_binder_program import Route
    from pst_structured_memory_model import KeySpec
    from itertools import islice
    # Actual compact guard catalogue uses S.P only for a work
    # projection; native packet route has no per-doc Python p table.
    # N is a safe upper on distinct target groups, not fake data.
    if S.P is None:S.P=Count(S.N)
    if not hasattr(S,'A'):S.A={}
    st=Counter();Q,_,_=catalog(S,W,postings,S.old_cp,minimum_fee,cp_cap,lambda:0,Syntax.count(3),st,1)
    # Catalogue priority is proposal-only from actual source count and
    # old NLL. Its syntax work envelope is NOT an inverse grammar cap.
    for P in islice(Q,limit):
        X=P.support.random(W);yield Route(P.guard),X,(),P.origin
        if keyed:
            # Existing architecture's typed causal writer alternatives,
            # explicitly offered by root, not inferred target labels.
            # All inverse expression depth is derived by actual value
            # proof graph, not this finite route menu.
            for content in (False,True):
                for writer in range(4):yield Route(P.guard,KeySpec(content,()),writer),X,(),'same actual guard + offered existing typed writer'

def run(a):
    limit=limit_as(a.as_limit);deadline=START+a.seconds;oldcp=Path(a.old).read_bytes();out=a.out;atomic(out+'.bin',oldcp)
    from predictive_state_operations import Tape,Work,Refused
    from pst_structured_memory_fit import Physical,PhysicalRefused
    from role_old_law import old_definition,ObservedSource
    from dgr_target_ledger import export,Unresolved
    from pst_compact_acquire_v2 import Postings
    from dgr_residual_acquire import fit_source
    source=None;W=None;packet=None;status='source prep pending';R=None;stages={};verified=[];proposal_meta=None;receipt=None
    try:
        if not oldcp.startswith(b'DGR1'):raise ValueError('strong frozen actual DGR1 baseline required')
        if a.cp_cap is not None and a.cp_cap<len(oldcp):raise ValueError('actual baseline outside hard CP cap')
        raw,O,source=load_source(a);bits=(8*max(1,len(raw))).bit_length()+8
        if bits>55:raise Refused('native prefix precision contract; explicit existing fallback needed')
        remain=deadline-perf_counter()
        if remain<=0:raise Refused('actual source prep deadline')
        W=Work(math.inf if a.work is None else a.work,math.inf if a.records is None else a.records,remain);phys=Physical(limit,'as');D=old_definition(oldcp)
        t=perf_counter();T=Tape.from_raw(D.base_cp,raw,O,W);stages['public_tape_seconds']=perf_counter()-t
        t=perf_counter();packet=export(a.lib,oldcp,raw,O,limit,deadline-perf_counter(),prefix_bits=bits,physical=phys);receipt=packet.receipt;packet.require_complete(prefix=True);packet.bind(oldcp,raw,O);stages['frozen_dgr_packet_seconds']=perf_counter()-t
        W.charge(len(raw),kind='actual_native_target_ledger_rows');P=Prefix(packet,bits);S=ObservedSource.from_packet(T,oldcp,W,bits,phys,packet,P);S.A={}
        cap=len(oldcp)+max(0,(S.raw_upper-1)//(8*S.scale));cap=min(cap,a.cp_cap)if a.cp_cap is not None else cap
        # Actual packet replay is a full private controller pass; default
        # time reservation is the measured actual DGR preparation pass,
        # an empirical budget decision not a throughput promise. Root
        # may supply a measured/contractual reservation instead.
        reserve=stages['frozen_dgr_packet_seconds']if a.verify_seconds is None else a.verify_seconds
        stages['verification_time_reservation']=reserve
        if deadline-perf_counter()<=reserve:raise Refused('no remaining source proposal plus measured replay reservation')
        def progress(cp,meta):
            from role_binder_program import Model
            if Model.read(cp).wire()!=cp:raise AssertionError('actual canonical decoded RBP CP')
            atomic(out+'.bin',cp);q=dict(meta,cp_sha256=sha256(cp).hexdigest(),cp_bytes=len(cp),elapsed=perf_counter()-START);verified.append(q);atomic_json(out+'.verified.json',q)
            print(json.dumps(dict(event='verified strict paid source incumbent',**q),default=str),flush=True)
        def proposed(cp,meta):
            nonlocal proposal_meta
            proposal_meta=dict(meta,cp_sha256=sha256(cp).hexdigest(),cp_bytes=len(cp),elapsed=perf_counter()-START)
            # Private proposal retained for explicit resume, never the
            # accepted CP until complete decoded source verification.
            atomic(out+'.proposal.bin',cp);atomic_json(out+'.proposal.json',proposal_meta)
        if a.route_cp:route=transferred(a.route_cp,S)
        else:
            t=perf_counter();post=Postings(T,W,S.fixed);stages['public_postings_seconds']=perf_counter()-t
            route=routes_default(S,W,post,cap,a.route_limit,a.keyed)
        M,R=fit_source(S,route,W,cp_cap=cap,replay_seconds=reserve,progress=progress,proposal_progress=proposed,route_limit=a.route_limit,refine=a.refine);status=R['status']
        if M is not None and not verified:raise AssertionError('verified source candidate callback missing')
    except (Refused,PhysicalRefused,Unresolved,MemoryError,RecursionError)as e:status='resource partial: '+(str(e)or type(e).__name__)
    finally:
        if packet is not None:packet.close()
    z=Path(out+'.bin').read_bytes();Q=dict(scope='actual frozen strong DGR source, causal inverse word proof/proposed shared typed Op, fixed independent cursor-fragment route; finite visited terms/routes/rates, other structures unresolved; no heldout',source=source,old_cp_bytes=len(oldcp),old_cp_sha256=sha256(oldcp).hexdigest(),cp_bytes=len(z),cp_sha256=sha256(z).hexdigest(),status=status,fit=R,verified=verified,unverified_proposal=proposal_meta,stages=stages,native_packet_receipt=receipt,actual_as_limit_bytes=limit,seconds_contract=a.seconds,elapsed_seconds=perf_counter()-START,named_work=None if W is None else W.n,peak_named_records=None if W is None else W.peak,work_by_kind=None if W is None else dict(W.stats),**nowusage())
    atomic_json(out+'.json',Q);print(json.dumps({k:Q[k]for k in ('status','cp_bytes','cp_sha256','verified','elapsed_seconds','peak_rss_kib','stages')},default=str),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('raw','metadata','old','out','lib'):p.add_argument('--'+k,required=True)
    p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);p.add_argument('--work',type=int);p.add_argument('--records',type=int);p.add_argument('--cp-cap',type=int);p.add_argument('--verify-seconds',type=float)
    p.add_argument('--route-cp',action='append',default=[]);p.add_argument('--route-limit',type=int);p.add_argument('--keyed',action='store_true');p.add_argument('--refine',action='store_true')
    a=p.parse_args()
    if not math.isfinite(a.seconds)or a.seconds<=0 or a.verify_seconds is not None and(not math.isfinite(a.verify_seconds)or a.verify_seconds<0)or a.route_limit is not None and a.route_limit<1:raise ValueError('actual declared resource/route contract')
    run(a)
